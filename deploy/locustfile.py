"""Mixed-workload Locust load test for single vs cluster UNSW-NB15 IDS deployment."""
from collections import Counter
import csv
import itertools
import os
from pathlib import Path
import sys
import threading
from uuid import uuid4

from locust import HttpUser, between, events, task

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from archive.distributed_training_starter.node_monitor import csv_flow, default_schema

TARGET_HOST = os.environ.get("TARGET_HOST", "172.31.31.153")
WEB_PORT = int(os.environ.get("WEB_PORT", "8001"))
INGEST_PORT = int(os.environ.get("INGEST_PORT", "8002"))
WEB_BASE = f"http://{TARGET_HOST}:{WEB_PORT}"
INGEST_BASE = f"http://{TARGET_HOST}:{INGEST_PORT}"

TOKEN_FILE = Path(
    os.environ.get(
        "INGEST_TOKEN_FILE",
        str(REPO_ROOT / "archive/distributed_training_starter/outputs/web_runtime/ingest.token"),
    )
)
CSV_PATH = Path(
    os.environ.get(
        "CSV_PATH",
        str(REPO_ROOT / "archive/distributed_training_starter/outputs/web_runtime/monitor_demo.csv"),
    )
)


def load_flows(csv_path):
    schema = default_schema()
    flows = []
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            flows.append(csv_flow(row, schema))
    if not flows:
        raise RuntimeError(f"No valid flows found in {csv_path}")
    return flows


FLOWS = load_flows(CSV_PATH)
FLOW_CYCLE = itertools.cycle(FLOWS)
FLOW_LOCK = threading.Lock()
REPLICA_COUNTS = Counter()
REPLICA_LOCK = threading.Lock()


def load_token():
    if os.environ.get("INGEST_TOKEN"):
        return os.environ["INGEST_TOKEN"].strip()
    return TOKEN_FILE.read_text(encoding="utf-8").strip()


INGEST_TOKEN = load_token()


def next_flow():
    with FLOW_LOCK:
        return next(FLOW_CYCLE)


def record_replica(response):
    served_by = response.headers.get("X-Served-By", "unknown")
    with REPLICA_LOCK:
        REPLICA_COUNTS[served_by] += 1


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    with REPLICA_LOCK:
        summary = dict(REPLICA_COUNTS)
    print(f"[locust] X-Served-By distribution: {summary}", flush=True)


class IdsClusterUser(HttpUser):
    host = WEB_BASE
    wait_time = between(0.05, 0.2)

    @task(7)
    def predict_flow(self):
        payload = {
            "sensor_id": "locust-sensor",
            "source": "csv_replay",
            "flow_id": f"locust-{uuid4().hex}",
            "flow": next_flow(),
        }
        headers = {
            "Authorization": "Bearer " + INGEST_TOKEN,
            "Content-Type": "application/json",
        }
        with self.client.post(
            f"{INGEST_BASE}/api/predict",
            json=payload,
            headers=headers,
            name="POST /api/predict",
            catch_response=True,
        ) as response:
            record_replica(response)
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:200]}")

    @task(2)
    def get_detections(self):
        with self.client.get(
            f"{WEB_BASE}/api/detections",
            name="GET /api/detections",
            catch_response=True,
        ) as response:
            record_replica(response)
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")

    @task(1)
    def get_schema(self):
        with self.client.get(
            f"{WEB_BASE}/api/schema",
            name="GET /api/schema",
            catch_response=True,
        ) as response:
            record_replica(response)
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
