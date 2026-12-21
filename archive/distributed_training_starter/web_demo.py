"""Loopback dashboard and JSON inference API for prepared UNSW-NB15 flows."""
import argparse
from collections import deque
import csv
from datetime import UTC, datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import re
import secrets
from pathlib import Path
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

HTTP_FIELDS = ("timestamp_utc", "request_id", "method", "path", "status",
               "duration_ms", "response_bytes", "scenario", "alert")
DETECTION_FIELDS = ("detection_id", "timestamp_utc", "flow_id", "predicted_class",
                    "is_attack", "model_score", "checkpoint_epoch", "duration_ms", "sensor_id", "source", "input_json")
MAX_BODY = 64 * 1024
STREAM_HEARTBEAT = 5


def csv_text(fieldnames, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


class Application:
    def __init__(self, data_path, checkpoint_path, preprocessor_path=None, sample_csv=None):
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
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.revision = 0
        self.stream_id = uuid4().hex
        self.closing = False
        self.class_totals = {name: 0 for name in self.names}
        self.inference_lock = threading.Lock()
        self.events = deque(maxlen=1000)
        self.detections = deque(maxlen=1000)
        self.burst_times = deque()
        self.received = self.attacks = 0
        self.sensors = {}
        self.recent = {}
        self.examples = {}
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
        indexes = np.concatenate([np.flatnonzero(data["y_test"] == i)[:5]
                                  for i in range(len(self.names))])
        test_rows = []
        if len(indexes):
            with torch.inference_mode():
                scores, predictions = self.net(torch.from_numpy(data["X_test"][indexes]).float()).softmax(1).max(1)
            for index, score, prediction in zip(indexes, scores.tolist(), predictions.tolist()):
                test_rows.append(dict(flow_id=str(data["test_ids"][index]),
                    true_class=self.names[data["y_test"][index]], predicted_class=self.names[prediction],
                    model_score=f"{score:.6f}", checkpoint_epoch=self.state["epoch"]))
        self.test_csv = csv_text(("flow_id", "true_class", "predicted_class", "model_score", "checkpoint_epoch"), test_rows)

    def schema(self):
        return dict(numeric=self.numeric, categorical={k: self.pp.vocab[k] for k in self.categorical},
                    classes=self.names, input_dim=self.state["input_dim"], checkpoint_epoch=self.state["epoch"],
                    example_classes=list(self.examples), required=self.required)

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
            raise ValueError(f"Thiếu trường: {', '.join(sorted(missing)) or 'không'}; "
                             f"trường không hỗ trợ: {', '.join(sorted(extra)) or 'không'}.")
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
        with self.lock:
            self.touch_sensor(sensor_id, source, error, status)
            return dict(self.sensors[sensor_id])

    def touch_sensor(self, sensor_id, source, error="", status="running"):
        if sensor_id not in self.sensors:
            if len(self.sensors) >= 128:
                raise ValueError("Đã đủ 128 sensor trong phiên server này.")
            self.sensors[sensor_id] = dict(sensor_id=sensor_id, accepted=0, attacks=0)
        self.sensors[sensor_id].update(source=source, status=status, last_seen=datetime.now(UTC).isoformat(),
                                     last_seen_unix=time.time(), error=error)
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
        if flow_id and key in self.recent:
            previous_fingerprint, previous_result = self.recent[key]
            if fingerprint != previous_fingerprint:
                raise ValueError("flow_id đã được sensor này dùng với input khác; hãy dùng flow_id mới.")
            with self.lock:
                self.touch_sensor(sensor_id, source)
            return previous_result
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
        result = dict(detection_id=uuid4().hex, timestamp_utc=datetime.now(UTC).isoformat(),
                      flow_id=flow_id, sensor_id=sensor_id, source=source,
                      predicted_class=predicted, is_attack=predicted != "Normal",
                      model_score=max(probabilities), checkpoint_epoch=self.state["epoch"],
                      duration_ms=round((time.perf_counter() - started) * 1000, 3),
                      probabilities=dict(zip(self.names, probabilities)), warnings=warnings, input=clean)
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
            if len(self.recent) > 1000:
                del self.recent[next(iter(self.recent))]
        return result

    def history(self):
        with self.lock:
            return dict(stream_id=self.stream_id, revision=self.revision, server_time=time.time(),
                        class_totals=dict(self.class_totals),
                        total=self.received, attacks=self.attacks, normal=self.received - self.attacks,
                        retained=len(self.detections), detections=list(self.detections)[-100:][::-1],
                        sensors=[dict(sensor) for sensor in self.sensors.values()])

    def stream_update(self, revision, timeout=STREAM_HEARTBEAT):
        with self.changed:
            self.changed.wait_for(lambda: self.closing or self.revision != revision, timeout=timeout)
            if self.closing:
                return "close", None
            if self.revision == revision:
                return "heartbeat", {"server_time": time.time()}
            return "snapshot", self.history()

    def stop_streams(self):
        with self.changed:
            self.closing = True
            self.changed.notify_all()

    def detection_csv(self):
        with self.lock:
            rows = [dict(row, input_json=json.dumps(row["input"], ensure_ascii=False))
                    for row in self.detections]
        for row in rows:
            if row["flow_id"].startswith(("=", "+", "-", "@")):
                row["flow_id"] = "'" + row["flow_id"]
        return csv_text(DETECTION_FIELDS, rows)


class Demo(BaseHTTPRequestHandler):
    def __init__(self, *args, app, ingest=False, token=None, **kwargs):
        self.app = app
        self.ingest = ingest
        self.token = token
        super().__init__(*args, **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def respond(self, status, body, content_type="application/json; charset=utf-8", filename=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False)
        data = body.encode("utf-8")
        request_id = uuid4().hex
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Request-ID", request_id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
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
                    revision = payload["revision"]
                    prefix = f'id: {payload["stream_id"]}:{revision}\n'
                message = prefix + f"event: {kind}\ndata: " + json.dumps(
                    payload, ensure_ascii=False, allow_nan=False) + "\n\n"
                self.wfile.write(message.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return

    def authorized(self):
        return bool(self.token) and secrets.compare_digest(
            self.headers.get("Authorization", "").encode("utf-8"), ("Bearer " + self.token).encode("utf-8"))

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
                self.respond(200, {"status": "ok"})
            else:
                self.respond(404, {"error": "Cổng này chỉ nhận dữ liệu từ sensor."})
            return
        if path == "/":
            self.respond(200, Path(__file__).with_name("web_dashboard.html").read_text(), "text/html; charset=utf-8")
        elif path == "/api/schema":
            self.respond(200, app.schema())
        elif path == "/api/detections":
            self.respond(200, app.history())
        elif path == "/api/stream":
            self.stream()
        elif path == "/api/example":
            name = parse_qs(url.query).get("class", ["Normal"])[0]
            if name not in app.examples:
                self.respond(404, {"error": "Không có mẫu raw của lớp này. Dùng --sample-csv hoặc tự nhập flow."})
            else:
                self.respond(200, {"flow": app.examples[name], "flow_id": f"example-{name}",
                                   "source_class": name, "source": "UNSW-NB15 test CSV"})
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
                app.events.append(dict(timestamp_utc=datetime.now(UTC).isoformat(), request_id=request_id,
                    method="GET", path=f"/demo/{scenario}", status=status,
                    duration_ms=round((time.perf_counter() - started) * 1000, 3),
                    response_bytes=size, scenario=scenario, alert=alert))

    def do_POST(self):
        if not self.ingest:
            self.respond(405, {"error": "Cổng web chỉ để xem. Gửi flow tới cổng ingest của node 0."})
            return
        if not self.authorized():
            self.respond(401, {"error": "Bearer token không hợp lệ."})
            return
        path = urlsplit(self.path).path
        if path not in ("/api/predict", "/api/heartbeat"):
            self.respond(404, {"error": "Endpoint không tồn tại."})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Dùng Content-Type: application/json."})
            return
        if self.headers.get("Transfer-Encoding"):
            self.respond(400, {"error": "Gửi JSON với Content-Length, không dùng chunked encoding."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BODY:
            self.respond(413 if size > MAX_BODY else 400, {"error": "Body JSON phải từ 1 đến 65536 byte."})
            return
        try:
            raw = self.rfile.read(size)
        except (TimeoutError, ConnectionError):
            self.respond(408, {"error": "Hết thời gian nhận body."})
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


def create_server(app, port, host="127.0.0.1", ingest=False, token=None):
    if ingest and not token:
        raise ValueError("Ingest listener requires a nonempty token.")
    return ThreadingHTTPServer((host, port), partial(Demo, app=app, ingest=ingest, token=token))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--preprocessor", type=Path, help="Default: preprocess.joblib beside data.npz")
    parser.add_argument("--sample-csv", type=Path, help="Optional raw test CSV for editable examples")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--ingest-host", help="Private address reachable from node 1, e.g. 172.31.31.153")
    parser.add_argument("--ingest-port", type=int, default=8002)
    parser.add_argument("--token-file", type=Path, help="Bearer token shared with node 1")
    args = parser.parse_args()
    if args.ingest_host and not args.token_file:
        parser.error("--ingest-host requires --token-file")
    torch.set_num_threads(1)
    try:
        app = Application(args.data, args.checkpoint, args.preprocessor, args.sample_csv)
        ingest_server = None
        if args.ingest_host:
            token = args.token_file.read_text().strip()
            if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
                raise ValueError("Token must contain at least 32 ASCII characters without whitespace.")
            ingest_server = create_server(app, args.ingest_port, args.ingest_host, ingest=True, token=token)
        try:
            server = create_server(app, args.port)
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
        print(f"Demo listening on http://127.0.0.1:{server.server_port}", flush=True)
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
