"""Node 1: replay real CSV features to node 0 over HTTP (stdlib) or MQTT (paho-mqtt)."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request
from uuid import uuid4

DEFAULT_NUMERIC_FEATURES = (
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdata",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
)
DEFAULT_CATEGORICAL_FEATURES = ("proto", "service", "state")


def default_schema():
    return {
        "numeric": list(DEFAULT_NUMERIC_FEATURES),
        "categorical": list(DEFAULT_CATEGORICAL_FEATURES),
        "required": list(DEFAULT_NUMERIC_FEATURES) + list(DEFAULT_CATEGORICAL_FEATURES),
    }


class Sender:
    def __init__(self, url, token, sensor_id):
        self.url = url.rstrip("/")
        self.token = token
        self.sensor_id = sensor_id
        self.stop = threading.Event()
        self.heartbeat_error = ""

    def request(self, path, payload=None, attempts=3):
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        headers = {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"}
        for attempt in range(attempts):
            try:
                opener = build_opener(ProxyHandler({}))
                with opener.open(Request(self.url + path, data=data, headers=headers), timeout=10) as response:
                    return json.load(response)
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                if error.code < 500 or attempt == attempts - 1:
                    raise ValueError(f"HTTP {error.code}: {detail}") from None
            except (URLError, TimeoutError, OSError) as error:
                if attempt == attempts - 1:
                    raise ValueError(f"Cannot reach node 0: {error}") from None
            if self.stop.wait(min(2 ** attempt, 5)):
                raise ValueError("Monitor stopped")
        raise ValueError("Request failed")

    def heartbeat(self, status="running", error=""):
        return self.request(
            "/api/heartbeat",
            {
                "sensor_id": self.sensor_id,
                "source": "csv_replay",
                "status": status,
                "error": error[:500],
            },
            attempts=1,
        )

    def heartbeat_loop(self):
        while not self.stop.wait(5):
            try:
                self.heartbeat()
                self.heartbeat_error = ""
            except ValueError as error:
                self.heartbeat_error = str(error)
                print("Heartbeat: " + str(error), file=sys.stderr, flush=True)


class MqttSender:
    """Lazy-imported paho-mqtt publisher for Cloud-Native broker ingestion."""

    def __init__(self, host, port, topic, sensor_id):
        try:
            import paho.mqtt.client as mqtt
        except ImportError as error:
            raise ValueError("MQTT transport requires paho-mqtt (pip install paho-mqtt).") from error
        self.host = host
        self.port = int(port)
        self.topic = topic
        self.sensor_id = sensor_id
        self.stop = threading.Event()
        api_version = getattr(mqtt, "CallbackAPIVersion", None)
        if api_version is not None:
            self.client = mqtt.Client(callback_api_version=api_version.VERSION2)
        else:
            self.client = mqtt.Client()
        self.client.reconnect_delay_set(min_delay=1, max_delay=15)
        self.client.connect(self.host, self.port, keepalive=30)
        self.client.loop_start()

    def publish_flow(self, payload):
        encoded = json.dumps(payload, allow_nan=False)
        info = self.client.publish(self.topic, encoded, qos=1)
        info.wait_for_publish(timeout=10)
        if info.rc != 0:
            raise ValueError(f"MQTT publish failed with rc={info.rc}")

    def close(self):
        self.stop.set()
        try:
            self.client.loop_stop()
        finally:
            try:
                self.client.disconnect()
            except Exception:
                pass


def csv_flow(row, schema):
    flow = {}
    for key in schema["numeric"]:
        value = row.get(key, row.get("ackdat") if key == "ackdata" else None)
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{key}: missing or invalid numeric CSV value") from None
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{key}: expected a finite nonnegative number")
        flow[key] = number
    for key in schema["categorical"]:
        value = row.get(key)
        if not isinstance(value, str) or not value or len(value) > 128:
            raise ValueError(f"{key}: missing or invalid categorical CSV value")
        flow[key] = value
    # id, attack_cat and label are intentionally never included in model input.
    return flow


def validate_csv_header(csv_path, schema):
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        header = csv.DictReader(stream).fieldnames or []
    columns = set(header)
    if "ackdat" in columns:
        columns.add("ackdata")
    missing = set(schema["required"]) - columns
    if missing:
        raise ValueError("CSV missing columns: " + ", ".join(sorted(missing)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport",
        choices=("http", "mqtt"),
        default="http",
        help="Delivery transport: http (default, stdlib-only) or mqtt (requires paho-mqtt)",
    )
    parser.add_argument("--url", default="http://172.31.31.153:8002", help="Private ingest URL on node 0 (http)")
    parser.add_argument("--token-file", type=Path, default=None, help="Bearer token file (required for http)")
    parser.add_argument("--mqtt-host", default="172.31.31.153", help="Mosquitto broker host (mqtt)")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="Mosquitto broker port (mqtt)")
    parser.add_argument("--mqtt-topic", default="ids/flows", help="MQTT publish topic (mqtt)")
    parser.add_argument("--csv", required=True, type=Path, help="CSV with all raw UNSW-NB15 feature columns")
    parser.add_argument("--sensor-id", default="ddp-node-1")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between rows")
    parser.add_argument("--limit", type=int, default=0, help="Rows per pass; 0 means all remaining rows")
    parser.add_argument("--start-row", type=int, default=1, help="First data row, counting from 1 (header excluded)")
    parser.add_argument("--loop", action="store_true", help="Repeat CSV replay until Ctrl+C")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0 or args.limit < 0 or args.start_row < 1:
        parser.error("Require interval >= 0, limit >= 0, start-row >= 1")
    if args.transport == "http" and args.token_file is None:
        parser.error("--token-file is required when --transport http")
    if not 1 <= args.mqtt_port <= 65535:
        parser.error("--mqtt-port must be between 1 and 65535")

    http_sender = None
    mqtt_sender = None
    thread = None
    final_status = "completed"
    final_error = ""
    sent = 0
    try:
        if args.transport == "http":
            token = args.token_file.read_text(encoding="utf-8").strip()
            if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
                raise ValueError("Token must contain at least 32 ASCII characters without whitespace")
            http_sender = Sender(args.url, token, args.sensor_id)
            schema = http_sender.request("/api/schema")
            validate_csv_header(args.csv, schema)
            http_sender.heartbeat()
            thread = threading.Thread(target=http_sender.heartbeat_loop, daemon=True)
            thread.start()
            stop_event = http_sender.stop
            print(f"Sensor {args.sensor_id}: CSV REPLAY (HTTP) -> {args.url}; source={args.csv.name}", flush=True)
        else:
            schema = default_schema()
            validate_csv_header(args.csv, schema)
            mqtt_sender = MqttSender(args.mqtt_host, args.mqtt_port, args.mqtt_topic, args.sensor_id)
            stop_event = mqtt_sender.stop
            print(
                f"Sensor {args.sensor_id}: CSV REPLAY (MQTT) -> "
                f"{args.mqtt_host}:{args.mqtt_port}/{args.mqtt_topic}; source={args.csv.name}",
                flush=True,
            )

        session = uuid4().hex[:12]
        file_tag = hashlib.sha256(args.csv.name.encode()).hexdigest()[:8]
        cycle = 0
        while not stop_event.is_set():
            cycle += 1
            count = 0
            with args.csv.open(newline="", encoding="utf-8-sig") as stream:
                for row_number, row in enumerate(csv.DictReader(stream), 1):
                    if row_number < args.start_row:
                        continue
                    flow = csv_flow(row, schema)
                    flow_id = f"{file_tag}:{session}:{cycle}:{row_number}"
                    payload = {
                        "flow_id": flow_id,
                        "sensor_id": args.sensor_id,
                        "source": "csv_replay",
                        "flow": flow,
                    }
                    if http_sender is not None:
                        result = http_sender.request("/api/predict", payload)
                        print(
                            json.dumps(
                                {
                                    "sensor_id": args.sensor_id,
                                    "csv_row": row_number,
                                    "flow_id": flow_id,
                                    "predicted_class": result["predicted_class"],
                                    "is_attack": result["is_attack"],
                                    "model_score": result["model_score"],
                                    "detection_id": result["detection_id"],
                                },
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )
                    else:
                        mqtt_sender.publish_flow(payload)
                        print(
                            json.dumps(
                                {
                                    "sensor_id": args.sensor_id,
                                    "csv_row": row_number,
                                    "flow_id": flow_id,
                                    "transport": "mqtt",
                                    "topic": args.mqtt_topic,
                                },
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )
                    sent += 1
                    count += 1
                    if args.limit and count >= args.limit:
                        break
                    if stop_event.wait(args.interval):
                        break
            if count == 0:
                raise ValueError("No data rows selected; check --start-row and CSV contents")
            if not args.loop:
                break
            if stop_event.wait(max(args.interval, 0.1)):
                break
    except KeyboardInterrupt:
        final_status = "stopped"
    except (OSError, ValueError, csv.Error) as error:
        final_status, final_error = "error", str(error)
        print("Monitor error: " + str(error), file=sys.stderr, flush=True)
    finally:
        if http_sender is not None:
            http_sender.stop.set()
            if thread is not None:
                thread.join(timeout=12)
            try:
                http_sender.heartbeat(status=final_status, error=final_error)
            except ValueError:
                pass
        if mqtt_sender is not None:
            mqtt_sender.close()
        print(f"Monitor {final_status}: sent={sent}", flush=True)
    return 1 if final_status == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
