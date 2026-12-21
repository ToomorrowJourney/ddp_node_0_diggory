"""MQTT-to-HTTP bridge: subscribe to Mosquitto ids/flows and forward to load-balanced Ingest API."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

import paho.mqtt.client as mqtt


def resolve_predict_url(target_url):
    cleaned = target_url.rstrip("/")
    if cleaned.endswith("/api/predict"):
        return cleaned
    return cleaned + "/api/predict"


def load_token(token_file):
    token = Path(token_file).read_text(encoding="utf-8").strip()
    if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError("Ingest token must contain at least 32 ASCII characters without whitespace.")
    return token


def post_prediction(predict_url, token, payload_bytes, attempts=3):
    opener = build_opener(ProxyHandler({}))
    headers = {
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
    }
    for attempt in range(attempts):
        try:
            request = Request(predict_url, data=payload_bytes, headers=headers, method="POST")
            with opener.open(request, timeout=15) as response:
                served_by = response.headers.get("X-Served-By", "")
                body = json.loads(response.read().decode("utf-8"))
                return response.status, body, served_by
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if error.code < 500 or attempt == attempts - 1:
                raise RuntimeError(f"HTTP {error.code}: {detail}") from None
        except (URLError, TimeoutError, OSError) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"Ingest unreachable: {error}") from None
        time.sleep(min(2 ** attempt, 4))
    raise RuntimeError("Failed to forward prediction.")


class MqttBridge:
    def __init__(self, mqtt_host, mqtt_port, mqtt_topic, ingest_target_url, token_file):
        self.mqtt_host = mqtt_host
        self.mqtt_port = int(mqtt_port)
        self.mqtt_topic = mqtt_topic
        self.predict_url = resolve_predict_url(ingest_target_url)
        self.token = load_token(token_file)
        api_version = getattr(mqtt, "CallbackAPIVersion", None)
        if api_version is not None:
            self.client = mqtt.Client(callback_api_version=api_version.VERSION2)
        else:
            self.client = mqtt.Client()
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if reason_code == 0:
            print(
                f"[mqtt-bridge] Connected to {self.mqtt_host}:{self.mqtt_port}, "
                f"subscribing to {self.mqtt_topic} -> {self.predict_url}",
                flush=True,
            )
            client.subscribe(self.mqtt_topic, qos=1)
        else:
            print(f"[mqtt-bridge] Connect failed rc={reason_code}", file=sys.stderr, flush=True)

    def _on_disconnect(self, client, userdata, *args):
        print("[mqtt-bridge] Disconnected from MQTT broker; will auto-reconnect.", file=sys.stderr, flush=True)

    def _on_message(self, client, userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8"))
            if not isinstance(payload, dict) or "flow" not in payload:
                print("[mqtt-bridge] Ignoring invalid message without 'flow' key.", file=sys.stderr, flush=True)
                return
            encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
            status, result, served_by = post_prediction(self.predict_url, self.token, encoded)
            print(
                json.dumps(
                    {
                        "status": status,
                        "flow_id": payload.get("flow_id", ""),
                        "sensor_id": payload.get("sensor_id", ""),
                        "predicted_class": result.get("predicted_class"),
                        "is_attack": result.get("is_attack"),
                        "served_by": served_by or result.get("served_by", ""),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        except Exception as error:
            print(f"[mqtt-bridge] Forward error: {error}", file=sys.stderr, flush=True)

    def run(self):
        def _handle_stop(signum, frame):
            print(f"[mqtt-bridge] Received signal {signum}, stopping...", flush=True)
            self.client.disconnect()

        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)

        while True:
            try:
                self.client.connect(self.mqtt_host, self.mqtt_port, keepalive=30)
                break
            except OSError as error:
                print(
                    f"[mqtt-bridge] Waiting for broker {self.mqtt_host}:{self.mqtt_port} ({error})...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(2)
        self.client.loop_forever(retry_first_connection=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mqtt-host", default=os.environ.get("MQTT_HOST", "172.31.31.153"))
    parser.add_argument("--mqtt-port", type=int, default=int(os.environ.get("MQTT_PORT", "1883")))
    parser.add_argument("--mqtt-topic", default=os.environ.get("MQTT_TOPIC", "ids/flows"))
    parser.add_argument(
        "--ingest-url",
        default=os.environ.get("INGEST_TARGET_URL", "http://nginx-lb:8002"),
        help="Base ingest URL or full /api/predict URL",
    )
    parser.add_argument(
        "--token-file",
        default=os.environ.get(
            "INGEST_TOKEN_FILE",
            "archive/distributed_training_starter/outputs/web_runtime/ingest.token",
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    bridge = MqttBridge(
        mqtt_host=args.mqtt_host,
        mqtt_port=args.mqtt_port,
        mqtt_topic=args.mqtt_topic,
        ingest_target_url=args.ingest_url,
        token_file=args.token_file,
    )
    bridge.run()


if __name__ == "__main__":
    main()
