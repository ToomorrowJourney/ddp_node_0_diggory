"""Loopback dashboard, JSON inference API, stateless Redis sync, and batch CSV import for UNSW-NB15."""
import argparse
from collections import deque
import csv
from datetime import UTC, datetime
from email.parser import BytesParser
from email.policy import default as email_policy_default
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import threading
import time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import torch

from unsw.data import features, load
from unsw.model import model

HTTP_FIELDS = (
    "timestamp_utc",
    "request_id",
    "method",
    "path",
    "status",
    "duration_ms",
    "response_bytes",
    "scenario",
    "alert",
)
DETECTION_FIELDS = (
    "detection_id",
    "timestamp_utc",
    "flow_id",
    "predicted_class",
    "is_attack",
    "model_score",
    "checkpoint_epoch",
    "duration_ms",
    "sensor_id",
    "source",
    "input_json",
)
MAX_BODY = 64 * 1024
MAX_IMPORT_BODY = 5 * 1024 * 1024
MAX_IMPORT_ROWS = 5000
MAX_HISTORY = 1000
STREAM_HEARTBEAT = 5
IGNORED_IMPORT_COLUMNS = frozenset({"id", "attack_cat", "label"})


class HttpApiError(Exception):
    """Structured API error carrying an explicit HTTP status code."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def csv_text(fieldnames, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def sanitize_filename(filename):
    base = Path(filename or "dataset.csv").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not cleaned:
        cleaned = "dataset.csv"
    if not cleaned.lower().endswith(".csv"):
        cleaned = cleaned + ".csv"
    return cleaned[:96]


def extract_csv_upload(content_type_header, raw_body, filename_hint=None):
    """Extract (csv_bytes, filename) from text/csv or multipart/form-data."""
    lowered = (content_type_header or "").split(";", 1)[0].strip().lower()
    if lowered in ("text/csv", "application/csv"):
        return raw_body, sanitize_filename(filename_hint or "dataset.csv")
    if lowered != "multipart/form-data":
        raise HttpApiError(415, "Dùng Content-Type: text/csv hoặc multipart/form-data.")
    header_block = (
        f"Content-Type: {content_type_header}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1", errors="replace")
    )
    try:
        message = BytesParser(policy=email_policy_default).parsebytes(header_block + raw_body)
    except Exception:
        raise HttpApiError(400, "Dữ liệu multipart/form-data không hợp lệ.") from None
    if not message.is_multipart():
        raise HttpApiError(400, "Thiếu phần dữ liệu file trong multipart/form-data.")
    chosen = None
    for part in message.iter_parts():
        part_name = part.get_param("name", header="content-disposition")
        part_filename = part.get_filename()
        if part_filename or part_name == "file":
            chosen = part
            break
    if chosen is None:
        raise HttpApiError(422, "Không tìm thấy trường file CSV trong multipart/form-data.")
    payload = chosen.get_payload(decode=True)
    if payload is None:
        raise HttpApiError(422, "Nội dung file CSV rỗng.")
    if len(payload) > MAX_IMPORT_BODY:
        raise HttpApiError(413, f"File CSV vượt giới hạn {MAX_IMPORT_BODY // (1024 * 1024)} MB.")
    return payload, sanitize_filename(chosen.get_filename() or filename_hint or "dataset.csv")


class RedisStateStore:
    """Shared stateless backend backed by Redis lists, hashes, and Pub/Sub."""

    DETECTIONS_KEY = "ids:detections"
    COUNTS_KEY = "ids:counts"
    SENSORS_KEY = "ids:sensors"
    DEDUP_KEY = "ids:dedup"
    DEDUP_ORDER_KEY = "ids:dedup_order"
    STREAM_ID_KEY = "ids:stream_id"
    EVENTS_CHANNEL = "ids:events"

    def __init__(self, redis_url, names, instance_id, on_event):
        try:
            import redis as redis_lib
        except ImportError as error:
            raise RuntimeError("REDIS_URL được đặt nhưng chưa cài thư viện 'redis'.") from error
        self._redis_lib = redis_lib
        self.redis_url = redis_url
        self.names = list(names)
        self.instance_id = instance_id
        self.on_event = on_event
        self.client = redis_lib.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        self.client.ping()
        self.client.setnx(self.STREAM_ID_KEY, uuid4().hex)
        self.stream_id = self.client.get(self.STREAM_ID_KEY) or uuid4().hex
        self._stop = threading.Event()
        self._pubsub = None
        self._thread = threading.Thread(target=self._subscribe_loop, daemon=True)
        self._thread.start()

    def _subscribe_loop(self):
        while not self._stop.is_set():
            pubsub = None
            try:
                sub_client = self._redis_lib.Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                )
                pubsub = sub_client.pubsub(ignore_subscribe_messages=True)
                self._pubsub = pubsub
                pubsub.subscribe(self.EVENTS_CHANNEL)
                while not self._stop.is_set():
                    message = pubsub.get_message(timeout=1.0)
                    if message and message.get("type") == "message":
                        revision = None
                        try:
                            parsed = json.loads(message.get("data", "{}"))
                            revision = parsed.get("revision")
                        except (TypeError, ValueError):
                            pass
                        self.on_event(revision)
            except Exception:
                if self._stop.wait(1.0):
                    break
            finally:
                if pubsub is not None:
                    try:
                        pubsub.close()
                    except Exception:
                        pass
                    self._pubsub = None

    def close(self):
        self._stop.set()
        if self._pubsub is not None:
            try:
                self._pubsub.close()
            except Exception:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def _publish(self, revision):
        payload = json.dumps(
            {
                "event": "update",
                "revision": int(revision),
                "served_by": self.instance_id,
                "server_time": time.time(),
            },
            ensure_ascii=False,
        )
        self.client.publish(self.EVENTS_CHANNEL, payload)

    def _dedup_field(self, sensor_id, flow_id):
        return f"{sensor_id}\x00{flow_id}"

    def get_dedup(self, sensor_id, flow_id):
        raw = self.client.hget(self.DEDUP_KEY, self._dedup_field(sensor_id, flow_id))
        if not raw:
            return None
        parsed = json.loads(raw)
        return parsed["fingerprint"], parsed["result"]

    def put_dedup(self, sensor_id, flow_id, fingerprint, result):
        field = self._dedup_field(sensor_id, flow_id)
        value = json.dumps({"fingerprint": fingerprint, "result": result}, ensure_ascii=False)
        pipe = self.client.pipeline()
        pipe.hset(self.DEDUP_KEY, field, value)
        pipe.lpush(self.DEDUP_ORDER_KEY, field)
        pipe.llen(self.DEDUP_ORDER_KEY)
        _, _, length = pipe.execute()
        if length > MAX_HISTORY:
            excess = self.client.lrange(self.DEDUP_ORDER_KEY, MAX_HISTORY, -1)
            pipe = self.client.pipeline()
            pipe.ltrim(self.DEDUP_ORDER_KEY, 0, MAX_HISTORY - 1)
            if excess:
                pipe.hdel(self.DEDUP_KEY, *excess)
            pipe.execute()

    def touch_sensor(self, sensor_id, source, error="", status="running", add_accepted=0, add_attacks=0):
        raw = self.client.hget(self.SENSORS_KEY, sensor_id)
        if raw:
            sensor = json.loads(raw)
        else:
            if self.client.hlen(self.SENSORS_KEY) >= 128:
                raise ValueError("Đã đủ 128 sensor trong phiên server này.")
            sensor = {"sensor_id": sensor_id, "accepted": 0, "attacks": 0}
        sensor.update(
            source=source,
            status=status,
            last_seen=datetime.now(UTC).isoformat(),
            last_seen_unix=time.time(),
            error=error,
            accepted=int(sensor.get("accepted", 0)) + int(add_accepted),
            attacks=int(sensor.get("attacks", 0)) + int(add_attacks),
        )
        pipe = self.client.pipeline()
        pipe.hset(self.SENSORS_KEY, sensor_id, json.dumps(sensor, ensure_ascii=False))
        pipe.hincrby(self.COUNTS_KEY, "revision", 1)
        _, rev = pipe.execute()
        self._publish(rev)
        return sensor, int(rev)

    def record_detection(self, result, sensor_id, source):
        raw_sensor = self.client.hget(self.SENSORS_KEY, sensor_id)
        if raw_sensor:
            sensor = json.loads(raw_sensor)
        else:
            if self.client.hlen(self.SENSORS_KEY) >= 128:
                raise ValueError("Đã đủ 128 sensor trong phiên server này.")
            sensor = {"sensor_id": sensor_id, "accepted": 0, "attacks": 0}
        is_attack = int(result["is_attack"])
        sensor.update(
            source=source,
            status="running",
            last_seen=datetime.now(UTC).isoformat(),
            last_seen_unix=time.time(),
            error="",
            accepted=int(sensor.get("accepted", 0)) + 1,
            attacks=int(sensor.get("attacks", 0)) + is_attack,
        )
        pipe = self.client.pipeline()
        pipe.lpush(self.DETECTIONS_KEY, json.dumps(result, ensure_ascii=False, allow_nan=False))
        pipe.ltrim(self.DETECTIONS_KEY, 0, MAX_HISTORY - 1)
        pipe.hincrby(self.COUNTS_KEY, "total", 1)
        if is_attack:
            pipe.hincrby(self.COUNTS_KEY, "attacks", 1)
        pipe.hincrby(self.COUNTS_KEY, "class:" + result["predicted_class"], 1)
        pipe.hset(self.SENSORS_KEY, sensor_id, json.dumps(sensor, ensure_ascii=False))
        pipe.hincrby(self.COUNTS_KEY, "revision", 1)
        responses = pipe.execute()
        rev = int(responses[-1])
        self._publish(rev)
        return rev

    def record_batch(self, detections_oldest_first, total_rows, attack_rows, class_counts, sensor_id, source):
        raw_sensor = self.client.hget(self.SENSORS_KEY, sensor_id)
        if raw_sensor:
            sensor = json.loads(raw_sensor)
        else:
            if self.client.hlen(self.SENSORS_KEY) >= 128:
                raise ValueError("Đã đủ 128 sensor trong phiên server này.")
            sensor = {"sensor_id": sensor_id, "accepted": 0, "attacks": 0}
        sensor.update(
            source=source,
            status="completed",
            last_seen=datetime.now(UTC).isoformat(),
            last_seen_unix=time.time(),
            error="",
            accepted=int(sensor.get("accepted", 0)) + int(total_rows),
            attacks=int(sensor.get("attacks", 0)) + int(attack_rows),
        )
        pipe = self.client.pipeline()
        if detections_oldest_first:
            serialized = [
                json.dumps(row, ensure_ascii=False, allow_nan=False)
                for row in detections_oldest_first
            ]
            pipe.lpush(self.DETECTIONS_KEY, *serialized)
            pipe.ltrim(self.DETECTIONS_KEY, 0, MAX_HISTORY - 1)
        pipe.hincrby(self.COUNTS_KEY, "total", int(total_rows))
        if attack_rows:
            pipe.hincrby(self.COUNTS_KEY, "attacks", int(attack_rows))
        for name, count in class_counts.items():
            if count:
                pipe.hincrby(self.COUNTS_KEY, "class:" + name, int(count))
        pipe.hset(self.SENSORS_KEY, sensor_id, json.dumps(sensor, ensure_ascii=False))
        pipe.hincrby(self.COUNTS_KEY, "revision", 1)
        responses = pipe.execute()
        rev = int(responses[-1])
        self._publish(rev)
        return rev

    def history(self):
        pipe = self.client.pipeline()
        pipe.hgetall(self.COUNTS_KEY)
        pipe.lrange(self.DETECTIONS_KEY, 0, 99)
        pipe.llen(self.DETECTIONS_KEY)
        pipe.hgetall(self.SENSORS_KEY)
        counts, recent_raw, retained, sensors_raw = pipe.execute()
        total = int(counts.get("total", 0))
        attacks = int(counts.get("attacks", 0))
        revision = int(counts.get("revision", 0))
        class_totals = {name: int(counts.get("class:" + name, 0)) for name in self.names}
        detections = [json.loads(item) for item in recent_raw]
        sensors = [json.loads(value) for value in sensors_raw.values()]
        return dict(
            stream_id=self.stream_id,
            revision=revision,
            server_time=time.time(),
            served_by=self.instance_id,
            class_totals=class_totals,
            total=total,
            attacks=attacks,
            normal=total - attacks,
            retained=int(retained),
            detections=detections,
            sensors=sensors,
        )

    def all_detections_chronological(self):
        raw = self.client.lrange(self.DETECTIONS_KEY, 0, MAX_HISTORY - 1)
        return [json.loads(item) for item in reversed(raw)]


class Application:
    def __init__(
        self,
        data_path,
        checkpoint_path,
        preprocessor_path=None,
        sample_csv=None,
        redis_url=None,
        instance_id=None,
        import_dir=None,
    ):
        data_path = Path(data_path)
        data = load(data_path)
        self.state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not {"model_state_dict", "epoch", "input_dim", "labels"} <= self.state.keys():
            raise ValueError("Checkpoint needs model_state_dict, epoch, input_dim and labels.")
        if self.state["labels"] != data["labels"] or self.state["input_dim"] != data["X_test"].shape[1]:
            raise ValueError("Checkpoint and prepared data have incompatible labels or feature width.")
        self.names = sorted(data["labels"], key=data["labels"].get)
        self.net = model(self.state["input_dim"], n_classes=len(self.names))
        self.net.load_state_dict(self.state["model_state_dict"])
        self.net.eval()
        self.pp = joblib.load(preprocessor_path or data_path.with_name("preprocess.joblib"))
        self.numeric = list(self.pp.numeric)
        self.categorical = list(self.pp.categorical)
        self.required = self.numeric + self.categorical
        probe = {key: float(self.pp.medians[key]) for key in self.numeric}
        probe.update({key: self.pp.vocab[key][0] for key in self.categorical})
        if self.pp.transform(pd.DataFrame([probe])).shape[1] != self.state["input_dim"]:
            raise ValueError("Preprocessor feature width differs from checkpoint.")

        self.instance_id = (
            instance_id
            or os.environ.get("INSTANCE_ID", "").strip()
            or socket.gethostname()
        )
        self.import_dir = (
            Path(import_dir)
            if import_dir is not None
            else Path(__file__).resolve().parent / "outputs" / "web_runtime" / "imported_datasets"
        )
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.revision = 0
        self.stream_id = uuid4().hex
        self.closing = False
        self.class_totals = {name: 0 for name in self.names}
        self.inference_lock = threading.Lock()
        self.events = deque(maxlen=MAX_HISTORY)
        self.detections = deque(maxlen=MAX_HISTORY)
        self.burst_times = deque()
        self.received = self.attacks = 0
        self.sensors = {}
        self.recent = {}
        self.examples = {}

        resolved_redis_url = (
            redis_url if redis_url is not None else os.environ.get("REDIS_URL", "").strip()
        )
        self.redis_store = None
        if resolved_redis_url:
            self.redis_store = RedisStateStore(
                resolved_redis_url,
                self.names,
                self.instance_id,
                self._on_redis_event,
            )
            self.stream_id = self.redis_store.stream_id

        audit_path = data_path.with_name("audit.json")
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
        sample_path = Path(sample_csv or audit.get("test_csv", ""))
        if sample_path.is_file():
            with pd.read_csv(sample_path, chunksize=10000) as chunks:
                for chunk in chunks:
                    if "attack_cat" not in chunk:
                        break
                    for name in self.names:
                        rows = chunk.loc[chunk.attack_cat == name]
                        if name not in self.examples and len(rows):
                            raw = features(rows.iloc[:1]).iloc[0].to_dict()
                            clean, _ = self.validate(raw)
                            self.examples[name] = clean
                    if len(self.examples) == len(self.names):
                        break

        indexes = np.concatenate(
            [np.flatnonzero(data["y_test"] == i)[:5] for i in range(len(self.names))]
        )
        test_rows = []
        if len(indexes):
            with torch.inference_mode():
                scores, predictions = (
                    self.net(torch.from_numpy(data["X_test"][indexes]).float()).softmax(1).max(1)
                )
            for index, score, prediction in zip(indexes, scores.tolist(), predictions.tolist()):
                test_rows.append(
                    dict(
                        flow_id=str(data["test_ids"][index]),
                        true_class=self.names[data["y_test"][index]],
                        predicted_class=self.names[prediction],
                        model_score=f"{score:.6f}",
                        checkpoint_epoch=self.state["epoch"],
                    )
                )
        self.test_csv = csv_text(
            ("flow_id", "true_class", "predicted_class", "model_score", "checkpoint_epoch"),
            test_rows,
        )

    def _on_redis_event(self, revision=None):
        with self.changed:
            if isinstance(revision, int) and revision > self.revision:
                self.revision = revision
            else:
                self.revision += 1
            self.changed.notify_all()

    def schema(self):
        return dict(
            numeric=self.numeric,
            categorical={k: self.pp.vocab[k] for k in self.categorical},
            classes=self.names,
            input_dim=self.state["input_dim"],
            checkpoint_epoch=self.state["epoch"],
            example_classes=list(self.examples),
            required=self.required,
            served_by=self.instance_id,
        )

    def validate(self, raw):
        if not isinstance(raw, dict):
            raise ValueError("flow phải là một JSON object chứa các đặc trưng UNSW-NB15.")
        raw = dict(raw)
        if "ackdat" in raw:
            if "ackdata" in raw:
                raise ValueError("Chỉ gửi một trong hai trường ackdat hoặc ackdata.")
            raw["ackdata"] = raw.pop("ackdat")
        missing, extra = set(self.required) - raw.keys(), raw.keys() - set(self.required)
        if missing or extra:
            raise ValueError(
                f"Thiếu trường: {', '.join(sorted(missing)) or 'không'}; "
                f"trường không hỗ trợ: {', '.join(sorted(extra)) or 'không'}."
            )
        clean, warnings = {}, []
        for key in self.numeric:
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} phải là số hữu hạn không âm.")
            try:
                number = float(value)
            except (OverflowError, ValueError):
                raise ValueError(f"{key} phải là số hữu hạn không âm.") from None
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{key} phải là số hữu hạn không âm.")
            clean[key] = number
        for key in self.categorical:
            value = raw[key]
            if not isinstance(value, str) or not value or len(value) > 128:
                raise ValueError(f"{key} phải là chuỗi từ 1 đến 128 ký tự.")
            clean[key] = value
            if value not in self.pp.vocab[key]:
                warnings.append(f"{key}={value}: chưa có trong train; mã hóa one-hot toàn 0.")
        return clean, warnings

    def sensor_info(self, payload):
        sensor_id = payload.get("sensor_id", "manual")
        source = payload.get("source", "manual")
        if not isinstance(sensor_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", sensor_id):
            raise ValueError("sensor_id cần 1–64 ký tự chữ, số hoặc _ . : -")
        if source not in ("csv_replay", "manual"):
            raise ValueError("source phải là csv_replay hoặc manual.")
        return sensor_id, source

    def heartbeat(self, payload):
        if not isinstance(payload, dict) or set(payload) - {"sensor_id", "source", "error", "status"}:
            raise ValueError("Heartbeat cần sensor_id, source và error tùy chọn.")
        sensor_id, source = self.sensor_info(payload)
        error = payload.get("error", "")
        status = payload.get("status", "running")
        if status not in ("running", "completed", "stopped", "error"):
            raise ValueError("Trạng thái sensor không hợp lệ.")
        if not isinstance(error, str) or len(error) > 500:
            raise ValueError("error phải là chuỗi tối đa 500 ký tự.")
        if self.redis_store is not None:
            sensor, rev = self.redis_store.touch_sensor(sensor_id, source, error, status)
            self._on_redis_event(rev)
            return dict(sensor)
        with self.lock:
            self.touch_sensor(sensor_id, source, error, status)
            return dict(self.sensors[sensor_id])

    def touch_sensor(self, sensor_id, source, error="", status="running"):
        if sensor_id not in self.sensors:
            if len(self.sensors) >= 128:
                raise ValueError("Đã đủ 128 sensor trong phiên server này.")
            self.sensors[sensor_id] = dict(sensor_id=sensor_id, accepted=0, attacks=0)
        self.sensors[sensor_id].update(
            source=source,
            status=status,
            last_seen=datetime.now(UTC).isoformat(),
            last_seen_unix=time.time(),
            error=error,
        )
        self.revision += 1
        self.changed.notify_all()

    def detect(self, payload):
        # Serialize inference and deduplicate retries by (sensor_id, flow_id).
        with self.inference_lock:
            return self._detect(payload)

    def _detect(self, payload):
        started = time.perf_counter()
        if not isinstance(payload, dict) or set(payload) - {"flow", "flow_id", "sensor_id", "source"}:
            raise ValueError('Body phải có dạng {"flow": {...}, "flow_id": "tùy chọn"}.')
        sensor_id, source = self.sensor_info(payload)
        clean, warnings = self.validate(payload.get("flow"))
        flow_id = payload.get("flow_id", "")
        if not isinstance(flow_id, str) or len(flow_id) > 128 or any(ord(c) < 32 for c in flow_id):
            raise ValueError("flow_id phải là chuỗi tối đa 128 ký tự, không chứa ký tự điều khiển.")
        fingerprint = json.dumps({"flow": clean, "source": source}, sort_keys=True)
        key = (sensor_id, flow_id)
        if flow_id:
            if self.redis_store is not None:
                cached = self.redis_store.get_dedup(sensor_id, flow_id)
                if cached is not None:
                    previous_fingerprint, previous_result = cached
                    if fingerprint != previous_fingerprint:
                        raise ValueError("flow_id đã được sensor này dùng với input khác; hãy dùng flow_id mới.")
                    _, rev = self.redis_store.touch_sensor(sensor_id, source)
                    self._on_redis_event(rev)
                    return previous_result
            elif key in self.recent:
                previous_fingerprint, previous_result = self.recent[key]
                if fingerprint != previous_fingerprint:
                    raise ValueError("flow_id đã được sensor này dùng với input khác; hãy dùng flow_id mới.")
                with self.lock:
                    self.touch_sensor(sensor_id, source)
                return previous_result
        if self.redis_store is None:
            with self.lock:
                if sensor_id not in self.sensors and len(self.sensors) >= 128:
                    raise ValueError("Đã đủ 128 sensor trong phiên server này.")
        encoded = self.pp.transform(pd.DataFrame([clean]))
        if encoded.shape != (1, self.state["input_dim"]) or not np.isfinite(encoded).all():
            raise ValueError("Đặc trưng sau tiền xử lý không hợp lệ.")
        with torch.inference_mode():
            probabilities = self.net(torch.from_numpy(encoded).float()).softmax(1)[0].tolist()
        if not all(math.isfinite(p) for p in probabilities):
            raise ValueError("Model không trả được điểm hữu hạn cho input này.")
        predicted = self.names[int(np.argmax(probabilities))]
        result = dict(
            detection_id=uuid4().hex,
            timestamp_utc=datetime.now(UTC).isoformat(),
            flow_id=flow_id,
            sensor_id=sensor_id,
            source=source,
            predicted_class=predicted,
            is_attack=predicted != "Normal",
            model_score=max(probabilities),
            checkpoint_epoch=self.state["epoch"],
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            probabilities=dict(zip(self.names, probabilities)),
            warnings=warnings,
            input=clean,
            served_by=self.instance_id,
        )
        if self.redis_store is not None:
            rev = self.redis_store.record_detection(result, sensor_id, source)
            if flow_id:
                self.redis_store.put_dedup(sensor_id, flow_id, fingerprint, result)
            self._on_redis_event(rev)
        else:
            with self.lock:
                self.detections.append(result)
                self.received += 1
                self.attacks += int(result["is_attack"])
                self.class_totals[predicted] += 1
                self.touch_sensor(sensor_id, source)
                self.sensors[sensor_id]["accepted"] += 1
                self.sensors[sensor_id]["attacks"] += int(result["is_attack"])
            if flow_id:
                self.recent[key] = (fingerprint, result)
                if len(self.recent) > MAX_HISTORY:
                    del self.recent[next(iter(self.recent))]
        return result

    def import_csv(self, csv_bytes, filename="dataset.csv"):
        """Validate, batch-classify, archive, and record an uploaded CSV dataset."""
        started = time.perf_counter()
        if not csv_bytes:
            raise HttpApiError(422, "File CSV rỗng.")
        if len(csv_bytes) > MAX_IMPORT_BODY:
            raise HttpApiError(413, f"File CSV vượt giới hạn {MAX_IMPORT_BODY // (1024 * 1024)} MB.")
        try:
            text = csv_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HttpApiError(422, "File CSV phải được mã hóa UTF-8 hợp lệ.") from None

        reader = csv.DictReader(io.StringIO(text, newline=""))
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            raise HttpApiError(422, "File CSV thiếu dòng tiêu đề (header).")
        header_set = set(fieldnames)
        if "ackdat" in header_set and "ackdata" in header_set:
            raise HttpApiError(422, "CSV không được chứa đồng thời cả hai cột ackdat và ackdata.")
        effective_columns = set(header_set)
        if "ackdat" in effective_columns:
            effective_columns.add("ackdata")
        missing = sorted(set(self.required) - effective_columns)
        if missing:
            raise HttpApiError(422, f"CSV thiếu các cột bắt buộc: {', '.join(missing)}.")

        clean_rows = []
        row_warnings = []
        for row_number, row in enumerate(reader, 1):
            if row_number > MAX_IMPORT_ROWS:
                raise HttpApiError(413, f"CSV vượt quá giới hạn tối đa {MAX_IMPORT_ROWS} dòng.")
            if None in row:
                raise HttpApiError(422, f"Dòng {row_number}: số cột vượt quá tiêu đề CSV.")
            clean = {}
            warnings = []
            for key in self.numeric:
                raw_val = row.get(key)
                if raw_val is None and key == "ackdata":
                    raw_val = row.get("ackdat")
                if raw_val is None or str(raw_val).strip() == "":
                    raise HttpApiError(422, f"Dòng {row_number}, cột {key}: giá trị số bị thiếu.")
                try:
                    number = float(raw_val)
                except (TypeError, ValueError, OverflowError):
                    raise HttpApiError(
                        422, f"Dòng {row_number}, cột {key}: phải là số hữu hạn không âm."
                    ) from None
                if not math.isfinite(number) or number < 0:
                    raise HttpApiError(422, f"Dòng {row_number}, cột {key}: phải là số hữu hạn không âm.")
                clean[key] = number
            for key in self.categorical:
                raw_val = row.get(key)
                if not isinstance(raw_val, str) or not raw_val or len(raw_val) > 128:
                    raise HttpApiError(
                        422, f"Dòng {row_number}, cột {key}: phải là chuỗi từ 1 đến 128 ký tự."
                    )
                clean[key] = raw_val
                if raw_val not in self.pp.vocab[key]:
                    warnings.append(f"{key}={raw_val}: chưa có trong train; mã hóa one-hot toàn 0.")
            clean_rows.append(clean)
            row_warnings.append(warnings)

        if not clean_rows:
            raise HttpApiError(422, "File CSV không có dòng dữ liệu nào.")

        df = pd.DataFrame(clean_rows)
        encoded = self.pp.transform(df)
        if encoded.shape != (len(clean_rows), self.state["input_dim"]) or not np.isfinite(encoded).all():
            raise HttpApiError(422, "Đặc trưng sau tiền xử lý chứa giá trị không hợp lệ.")

        with self.inference_lock:
            probs_chunks = []
            with torch.inference_mode():
                tensor_x = torch.from_numpy(encoded).float()
                for batch in tensor_x.split(1024):
                    probs_chunks.append(self.net(batch).softmax(1).cpu().numpy())
            probs_all = np.concatenate(probs_chunks, axis=0)

        if not np.isfinite(probs_all).all():
            raise HttpApiError(422, "Model không trả được xác suất hữu hạn cho tập dữ liệu này.")

        pred_indices = probs_all.argmax(axis=1)
        class_counts = {name: int(np.sum(pred_indices == i)) for i, name in enumerate(self.names)}
        rows_processed = len(clean_rows)
        normal_rows = class_counts.get("Normal", 0)
        attack_rows = rows_processed - normal_rows

        self.import_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        batch_id = uuid4().hex[:8]
        safe_name = sanitize_filename(filename)
        saved_path = self.import_dir / f"{stamp}_{batch_id}_{safe_name}"
        saved_path.write_bytes(csv_bytes)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        per_row_ms = round(elapsed_ms / max(rows_processed, 1), 3)
        now_iso = datetime.now(UTC).isoformat()

        start_idx = max(0, rows_processed - MAX_HISTORY)
        recent_detections = []
        for idx in range(start_idx, rows_processed):
            pred_name = self.names[int(pred_indices[idx])]
            row_probs = probs_all[idx].tolist()
            recent_detections.append(
                dict(
                    detection_id=uuid4().hex,
                    timestamp_utc=now_iso,
                    flow_id=f"import:{batch_id}:{idx + 1}",
                    sensor_id="dataset-import",
                    source="csv_import",
                    predicted_class=pred_name,
                    is_attack=pred_name != "Normal",
                    model_score=float(max(row_probs)),
                    checkpoint_epoch=self.state["epoch"],
                    duration_ms=per_row_ms,
                    probabilities=dict(zip(self.names, row_probs)),
                    warnings=row_warnings[idx],
                    input=clean_rows[idx],
                    served_by=self.instance_id,
                )
            )

        if self.redis_store is not None:
            rev = self.redis_store.record_batch(
                recent_detections,
                rows_processed,
                attack_rows,
                class_counts,
                "dataset-import",
                "csv_import",
            )
            self._on_redis_event(rev)
        else:
            with self.lock:
                self.detections.extend(recent_detections)
                self.received += rows_processed
                self.attacks += attack_rows
                for name, count in class_counts.items():
                    self.class_totals[name] += count
                self.touch_sensor("dataset-import", "csv_import", status="completed")
                self.sensors["dataset-import"]["accepted"] += rows_processed
                self.sensors["dataset-import"]["attacks"] += attack_rows

        return {
            "rows_processed": rows_processed,
            "class_counts": class_counts,
            "attack_rows": attack_rows,
            "normal_rows": normal_rows,
            "served_by": self.instance_id,
            "saved_path": str(saved_path),
            "elapsed_ms": elapsed_ms,
        }

    def history(self):
        if self.redis_store is not None:
            return self.redis_store.history()
        with self.lock:
            return dict(
                stream_id=self.stream_id,
                revision=self.revision,
                server_time=time.time(),
                served_by=self.instance_id,
                class_totals=dict(self.class_totals),
                total=self.received,
                attacks=self.attacks,
                normal=self.received - self.attacks,
                retained=len(self.detections),
                detections=list(self.detections)[-100:][::-1],
                sensors=[dict(sensor) for sensor in self.sensors.values()],
            )

    def stream_update(self, revision, timeout=STREAM_HEARTBEAT):
        with self.changed:
            self.changed.wait_for(lambda: self.closing or self.revision != revision, timeout=timeout)
            if self.closing:
                return "close", None
            if self.revision == revision:
                return "heartbeat", {"server_time": time.time(), "served_by": self.instance_id}
            snapshot = self.history()
            if snapshot["revision"] > self.revision:
                self.revision = snapshot["revision"]
            return "snapshot", snapshot

    def stop_streams(self):
        with self.changed:
            self.closing = True
            self.changed.notify_all()
        if self.redis_store is not None:
            self.redis_store.close()

    def detection_csv(self):
        if self.redis_store is not None:
            source_rows = self.redis_store.all_detections_chronological()
        else:
            with self.lock:
                source_rows = list(self.detections)
        rows = [
            dict(row, input_json=json.dumps(row["input"], ensure_ascii=False))
            for row in source_rows
        ]
        for row in rows:
            if row["flow_id"].startswith(("=", "+", "-", "@")):
                row["flow_id"] = "'" + row["flow_id"]
        return csv_text(DETECTION_FIELDS, rows)


class Demo(BaseHTTPRequestHandler):
    def __init__(self, *args, app, ingest=False, token=None, allow_web_import=False, **kwargs):
        self.app = app
        self.ingest = ingest
        self.token = token
        self.allow_web_import = allow_web_import
        super().__init__(*args, **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def respond(self, status, body, content_type="application/json; charset=utf-8", filename=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False)
        data = body.encode("utf-8")
        request_id = uuid4().hex
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Request-ID", request_id)
        self.send_header("X-Served-By", self.app.instance_id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if status in (408, 413):
            self.close_connection = True
            self.send_header("Connection", "close")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        return request_id, len(data)

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Served-By", self.app.instance_id)
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.close_connection = True
        revision = -1
        try:
            self.wfile.write(b"retry: 1500\n\n")
            self.wfile.flush()
            while True:
                kind, payload = self.app.stream_update(revision)
                if kind == "close":
                    return
                prefix = ""
                if kind == "snapshot":
                    revision = self.app.revision
                    prefix = f'id: {payload["stream_id"]}:{payload["revision"]}\n'
                message = (
                    prefix
                    + f"event: {kind}\ndata: "
                    + json.dumps(payload, ensure_ascii=False, allow_nan=False)
                    + "\n\n"
                )
                self.wfile.write(message.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return

    def authorized(self):
        return bool(self.token) and secrets.compare_digest(
            self.headers.get("Authorization", "").encode("utf-8"),
            ("Bearer " + self.token).encode("utf-8"),
        )

    def _read_body(self, max_size):
        if self.headers.get("Transfer-Encoding"):
            raise HttpApiError(400, "Gửi body với Content-Length, không dùng chunked encoding.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0:
            raise HttpApiError(400, f"Body phải từ 1 đến {max_size} byte.")
        if size > max_size:
            raise HttpApiError(413, f"Body vượt quá giới hạn {max_size} byte.")
        try:
            return self.rfile.read(size)
        except (TimeoutError, ConnectionError):
            raise HttpApiError(408, "Hết thời gian nhận body.") from None

    def _handle_dataset_import(self):
        try:
            raw = self._read_body(MAX_IMPORT_BODY)
            csv_bytes, filename = extract_csv_upload(
                self.headers.get("Content-Type", ""),
                raw,
                filename_hint=self.headers.get("X-Filename"),
            )
            result = self.app.import_csv(csv_bytes, filename=filename)
        except HttpApiError as error:
            self.respond(error.status, {"error": error.message})
            return
        except (ValueError, TypeError) as error:
            self.respond(422, {"error": str(error)})
            return
        self.respond(200, result)

    def do_GET(self):
        started = time.perf_counter()
        url = urlsplit(self.path)
        path = url.path
        app = self.app
        if self.ingest:
            if not self.authorized():
                self.respond(401, {"error": "Bearer token không hợp lệ."})
            elif path == "/api/schema":
                self.respond(200, app.schema())
            elif path == "/health":
                self.respond(200, {"status": "ok", "served_by": app.instance_id})
            else:
                self.respond(404, {"error": "Cổng này chỉ nhận dữ liệu từ sensor."})
            return
        if path == "/":
            self.respond(
                200,
                Path(__file__).with_name("web_dashboard.html").read_text(encoding="utf-8"),
                "text/html; charset=utf-8",
            )
        elif path == "/health":
            self.respond(200, {"status": "ok", "served_by": app.instance_id})
        elif path == "/api/schema":
            self.respond(200, app.schema())
        elif path == "/api/detections":
            self.respond(200, app.history())
        elif path == "/api/stream":
            self.stream()
        elif path == "/api/example":
            name = parse_qs(url.query).get("class", ["Normal"])[0]
            if name not in app.examples:
                self.respond(
                    404,
                    {"error": "Không có mẫu raw của lớp này. Dùng --sample-csv hoặc tự nhập flow."},
                )
            else:
                self.respond(
                    200,
                    {
                        "flow": app.examples[name],
                        "flow_id": f"example-{name}",
                        "source_class": name,
                        "source": "UNSW-NB15 test CSV",
                    },
                )
        elif path == "/predictions.csv":
            self.respond(200, app.detection_csv(), "text/csv; charset=utf-8", "predictions.csv")
        elif path == "/test-predictions.csv":
            self.respond(200, app.test_csv, "text/csv; charset=utf-8", "test_predictions.csv")
        elif path == "/export.csv":
            with app.lock:
                body = csv_text(HTTP_FIELDS, list(app.events))
            self.respond(200, body, "text/csv; charset=utf-8", "http_requests.csv")
        elif path == "/favicon.ico":
            self.respond(204, "", "image/x-icon")
        else:
            status, body, scenario, alert = 200, "OK\n", "normal", ""
            if path == "/demo/burst":
                scenario = "burst"
                with app.lock:
                    now = time.monotonic()
                    while app.burst_times and now - app.burst_times[0] >= 5:
                        app.burst_times.popleft()
                    app.burst_times.append(now)
                    if len(app.burst_times) >= 5:
                        alert = "burst_threshold"
            elif path != "/demo/normal":
                status, body, scenario, alert = 404, "Not found\n", "missing", "http_404"
            with app.lock:
                request_id, size = self.respond(status, body, "text/plain; charset=utf-8")
                app.events.append(
                    dict(
                        timestamp_utc=datetime.now(UTC).isoformat(),
                        request_id=request_id,
                        method="GET",
                        path=f"/demo/{scenario}",
                        status=status,
                        duration_ms=round((time.perf_counter() - started) * 1000, 3),
                        response_bytes=size,
                        scenario=scenario,
                        alert=alert,
                    )
                )

    def do_POST(self):
        path = urlsplit(self.path).path
        if not self.ingest:
            if self.allow_web_import and path == "/api/dataset/import":
                self._handle_dataset_import()
                return
            self.respond(405, {"error": "Cổng web chỉ để xem. Gửi flow tới cổng ingest của node 0."})
            return
        if not self.authorized():
            self.respond(401, {"error": "Bearer token không hợp lệ."})
            return
        if path == "/api/dataset/import":
            self._handle_dataset_import()
            return
        if path not in ("/api/predict", "/api/heartbeat"):
            self.respond(404, {"error": "Endpoint không tồn tại."})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Dùng Content-Type: application/json."})
            return
        try:
            raw = self._read_body(MAX_BODY)
        except HttpApiError as error:
            self.respond(error.status, {"error": error.message})
            return
        try:
            def reject_constant(value):
                raise ValueError(f"Giá trị JSON không hợp lệ: {value}")

            payload = json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
        except (ValueError, UnicodeError, RecursionError):
            self.respond(400, {"error": "JSON không hợp lệ; không hỗ trợ NaN hoặc Infinity."})
            return
        try:
            result = self.app.heartbeat(payload) if path == "/api/heartbeat" else self.app.detect(payload)
        except (ValueError, TypeError) as error:
            self.respond(422, {"error": str(error)})
            return
        self.respond(200, result)


def create_server(app, port, host="127.0.0.1", ingest=False, token=None, allow_web_import=None):
    if ingest and not token:
        raise ValueError("Ingest listener requires a nonempty token.")
    if allow_web_import is None:
        allow_web_import = os.environ.get("ALLOW_WEB_IMPORT", "0") == "1"
    return ThreadingHTTPServer(
        (host, port),
        partial(Demo, app=app, ingest=ingest, token=token, allow_web_import=bool(allow_web_import)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--preprocessor", type=Path, help="Default: preprocess.joblib beside data.npz")
    parser.add_argument("--sample-csv", type=Path, help="Optional raw test CSV for editable examples")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for web dashboard listener")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--ingest-host", help="Private address reachable from node 1, e.g. 172.31.31.153")
    parser.add_argument("--ingest-port", type=int, default=8002)
    parser.add_argument("--token-file", type=Path, help="Bearer token shared with node 1")
    parser.add_argument("--redis-url", default=None, help="Optional Redis URL (overrides REDIS_URL env)")
    parser.add_argument("--instance-id", default=None, help="Replica identifier for X-Served-By")
    args = parser.parse_args()
    if args.ingest_host and not args.token_file:
        parser.error("--ingest-host requires --token-file")
    torch.set_num_threads(1)
    try:
        app = Application(
            args.data,
            args.checkpoint,
            args.preprocessor,
            args.sample_csv,
            redis_url=args.redis_url,
            instance_id=args.instance_id,
        )
        ingest_server = None
        if args.ingest_host:
            token = args.token_file.read_text(encoding="utf-8").strip()
            if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
                raise ValueError("Token must contain at least 32 ASCII characters without whitespace.")
            ingest_server = create_server(app, args.ingest_port, args.ingest_host, ingest=True, token=token)
        try:
            server = create_server(app, args.port, host=args.host)
        except OSError:
            if ingest_server:
                ingest_server.server_close()
            raise
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Cannot start web demo: {error}\n")
    ingest_thread = None
    if ingest_server:
        ingest_thread = threading.Thread(target=ingest_server.serve_forever, daemon=True)
        ingest_thread.start()
        print(f"Sensor ingest listening on http://{args.ingest_host}:{ingest_server.server_port}", flush=True)
    with server:
        print(
            f"Demo listening on http://{args.host}:{server.server_port} (instance={app.instance_id})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nWeb stopped.", flush=True)
        finally:
            app.stop_streams()
            if ingest_server:
                ingest_server.shutdown()
                ingest_server.server_close()
                ingest_thread.join(timeout=5)


if __name__ == "__main__":
    main()
