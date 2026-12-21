"""Exercise raw-flow inference through the HTTP interface, without external data."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

import joblib
import numpy as np
import pandas as pd
import torch

from archive.distributed_training_starter.web_demo import Application, create_server, MAX_BODY
from unsw.data import LABELS, Preprocessor
from unsw.model import model


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.raw = pd.DataFrame({'dur': [0., 10.] * 10, 'spkts': [1., 3.] * 10,
            'ackdat': [0., .1] * 10, 'proto': ['tcp'] * 20,
            'service': ['http'] * 20, 'state': ['FIN'] * 20,
            'attack_cat': list(LABELS) * 2, 'label': [0] * 20})
        pp = Preprocessor().fit(cls.raw)
        encoded = pp.transform(cls.raw)
        np.savez(cls.root / 'data.npz', X_test=encoded, y_test=np.arange(20) % 10,
                 test_ids=np.array([f'test:{i}' for i in range(20)]))
        (cls.root / 'labels.json').write_text(json.dumps(LABELS))
        joblib.dump(pp, cls.root / 'preprocess.joblib')
        cls.raw.to_csv(cls.root / 'samples.csv', index=False)
        net = model(encoded.shape[1])
        # Known classifier: dur=0 is Normal; dur=10 is DoS after real preprocessing.
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
            for index in (0, 2, 4, 6):
                net[index].weight[0, 0] = 1
            net[8].bias[0] = .2
            net[8].weight[LABELS['DoS'], 0] = 4
        torch.save({'input_dim': encoded.shape[1], 'labels': LABELS, 'epoch': 1,
                    'model_state_dict': net.state_dict()}, cls.root / 'best.pt')
        cls.app = Application(cls.root / 'data.npz', cls.root / 'best.pt', sample_csv=cls.root / 'samples.csv')
        cls.server = create_server(cls.app, 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.token = 'test-token-' + 'x' * 32
        cls.ingest = create_server(cls.app, 0, ingest=True, token=cls.token)
        cls.ingest_thread = threading.Thread(target=cls.ingest.serve_forever, daemon=True)
        cls.ingest_thread.start()
        cls.ingest_base = f'http://127.0.0.1:{cls.ingest.server_port}'
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'
        cls.opener = build_opener(ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.app.stop_streams()
        cls.ingest.shutdown()
        cls.ingest.server_close()
        cls.ingest_thread.join(timeout=5)
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def setUp(self):
        with self.app.lock:
            self.app.detections.clear()
            self.app.events.clear()
            self.app.burst_times.clear()
            self.app.sensors.clear()
            self.app.recent.clear()
            self.app.received = self.app.attacks = 0
            self.app.class_totals = {name: 0 for name in self.app.names}
            self.app.revision += 1
            self.app.changed.notify_all()

    def request(self, path, payload=None, raw=None, content_type='application/json'):
        data = raw if raw is not None else (None if payload is None else json.dumps(payload).encode())
        base = self.base if data is None else self.ingest_base
        request = Request(base + path, data=data, headers={'Content-Type': content_type, 'Authorization': 'Bearer ' + self.token})
        try:
            with self.opener.open(request, timeout=3) as response:
                return response.status, response.read(), response.headers
        except HTTPError as error:
            return error.code, error.read(), error.headers

    def flow(self, dur=0):
        return {'dur': dur, 'spkts': 1, 'ackdata': 0, 'proto': 'tcp', 'service': 'http', 'state': 'FIN'}

    def test_changed_local_input_changes_prediction_and_history(self):
        for duration, name in ((0, 'Normal'), (10, 'DoS')):
            status, raw, headers = self.request('/api/predict', {'flow': self.flow(duration), 'flow_id': f'local-{duration}'})
            self.assertEqual(status, 200)
            row = json.loads(raw)
            self.assertEqual(row['predicted_class'], name)
            self.assertEqual(row['is_attack'], name != 'Normal')
            self.assertEqual(row['input']['dur'], duration)
            self.assertAlmostEqual(sum(row['probabilities'].values()), 1, places=5)
            self.assertIn('X-Request-ID', headers)
        history = json.loads(self.request('/api/detections')[1])
        self.assertEqual((history['total'], history['normal'], history['attacks']), (2, 1, 1))
        self.assertEqual(history['detections'][0]['flow_id'], 'local-10')

    def test_schema_and_examples_have_real_features_without_labels(self):
        schema = json.loads(self.request('/api/schema')[1])
        self.assertIn('ackdata', schema['numeric'])
        self.assertEqual(set(schema['example_classes']), set(LABELS))
        sample = json.loads(self.request('/api/example?class=DoS')[1])
        self.assertEqual(sample['source_class'], 'DoS')
        self.assertNotIn('attack_cat', sample['flow'])
        self.assertNotIn('label', sample['flow'])
        self.assertEqual(set(sample['flow']), set(schema['required']))
        self.assertEqual(self.request('/api/example?class=unknown')[0], 404)
        self.assertEqual(json.loads(self.request('/api/detections')[1])['total'], 0)

    def test_validation_rejects_bad_input_without_creating_detections(self):
        bad = [None, [], {}, {'dur': 0}, dict(self.flow(), attack_cat='Normal'),
               dict(self.flow(), dur=-1), dict(self.flow(), dur=True),
               dict(self.flow(), dur='10'), dict(self.flow(), dur=None),
               dict(self.flow(), proto=42), dict(self.flow(), state='')]
        for flow in bad:
            with self.subTest(flow=flow):
                status, body, _ = self.request('/api/predict', {'flow': flow})
                self.assertEqual(status, 422)
                self.assertIn('error', json.loads(body))
        self.assertEqual(json.loads(self.request('/api/detections')[1])['total'], 0)

    def test_alias_and_unknown_category_follow_training_preprocessor(self):
        flow = self.flow()
        flow['ackdat'] = flow.pop('ackdata')
        flow['proto'] = 'new-protocol'
        status, raw, _ = self.request('/api/predict', {'flow': flow})
        self.assertEqual(status, 200)
        result = json.loads(raw)
        self.assertEqual(len(result['warnings']), 1)
        self.assertEqual(result['input']['ackdata'], 0)
        flow['ackdata'] = 0
        self.assertEqual(self.request('/api/predict', {'flow': flow})[0], 422)

    def test_invalid_json_content_type_size_and_paths(self):
        for raw in (b'{', b'{"flow": NaN}', b'{"flow": Infinity}', b'\xff', b'[' * 2000):
            self.assertEqual(self.request('/api/predict', raw=raw)[0], 400)
        self.assertEqual(self.request('/api/predict', raw=b'{}', content_type='text/plain')[0], 415)
        self.assertEqual(self.request('/api/predict', raw=b'x' * (MAX_BODY+1))[0], 413)
        self.assertEqual(self.request('/api/no-such-endpoint', payload={})[0], 404)
        self.assertEqual(self.request('/api/predict', {'flow': self.flow()})[0], 200)

    def test_csv_contains_received_input_and_not_test_snapshot(self):
        self.request('/api/predict', {'flow': self.flow(), 'flow_id': '=formula'})
        status, raw, headers = self.request('/predictions.csv')
        rows = list(csv.DictReader(io.StringIO(raw.decode())))
        self.assertEqual(status, 200)
        self.assertIn('attachment', headers['Content-Disposition'])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['flow_id'], "'=formula")
        self.assertEqual(json.loads(rows[0]['input_json'])['dur'], 0)
        snapshot = list(csv.DictReader(io.StringIO(self.request('/test-predictions.csv')[1].decode())))
        self.assertEqual(len(snapshot), 20)
        self.assertIn('true_class', snapshot[0])

    def test_http_demo_does_not_increment_model_detection_count(self):
        self.assertEqual(self.request('/demo/normal')[0], 200)
        self.assertEqual(self.request('/demo/missing')[0], 404)
        for _ in range(6):
            self.request('/demo/burst')
        events = list(csv.DictReader(io.StringIO(self.request('/export.csv')[1].decode())))
        self.assertEqual(len(events), 8)
        self.assertEqual(events[1]['alert'], 'http_404')
        self.assertEqual(sum(row['alert'] == 'burst_threshold' for row in events), 2)
        self.assertEqual(json.loads(self.request('/api/detections')[1])['total'], 0)

    def test_idle_browser_connection_does_not_block_api(self):
        with socket.create_connection(('127.0.0.1', self.server.server_port), timeout=2):
            self.assertEqual(self.request('/api/schema')[0], 200)
            self.assertEqual(self.request('/api/predict', {'flow': self.flow()})[0], 200)

    def test_concurrent_local_senders_preserve_history_and_counters(self):
        def send(index):
            opener = build_opener(ProxyHandler({}))
            body = json.dumps({'flow': self.flow(10 if index % 2 else 0), 'flow_id': f'parallel-{index}'}).encode()
            with opener.open(Request(self.ingest_base + '/api/predict', data=body,
                    headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.token}), timeout=5) as response:
                return json.load(response)['detection_id']
        with ThreadPoolExecutor(max_workers=4) as pool:
            identifiers = list(pool.map(send, range(12)))
        self.assertEqual(len(set(identifiers)), 12)
        history = json.loads(self.request('/api/detections')[1])
        self.assertEqual((history['total'], history['normal'], history['attacks']), (12, 6, 6))

    def test_node1_monitor_sends_only_features_from_csv(self):
        token_file = self.root / 'monitor.token'
        token_file.write_text(self.token)
        result = subprocess.run([sys.executable, 'archive/distributed_training_starter/node_monitor.py',
            '--url', self.ingest_base, '--token-file', str(token_file), '--csv', str(self.root / 'samples.csv'),
            '--sensor-id', 'ddp-node-1', '--interval', '0', '--limit', '2'],
            capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.app.received, 2)
        history = self.app.history()
        self.assertEqual(history['sensors'][0]['status'], 'completed')
        self.assertEqual(history['sensors'][0]['accepted'], 2)
        for row in history['detections']:
            self.assertEqual(row['sensor_id'], 'ddp-node-1')
            self.assertEqual(row['source'], 'csv_replay')
            self.assertNotIn('label', row['input'])
            self.assertNotIn('attack_cat', row['input'])

    def test_retry_deduplication_and_conflicting_flow_ids(self):
        payload = {'flow': self.flow(), 'flow_id': 'node1-row-1', 'sensor_id': 'ddp-node-1', 'source': 'csv_replay'}
        first = json.loads(self.request('/api/predict', payload)[1])
        second = json.loads(self.request('/api/predict', payload)[1])
        self.assertEqual(first['detection_id'], second['detection_id'])
        self.assertEqual(self.app.received, 1)
        payload['flow']['dur'] = 10
        self.assertEqual(self.request('/api/predict', payload)[0], 422)
        self.assertEqual(self.app.received, 1)

    def test_readonly_web_and_authenticated_ingest(self):
        body = json.dumps({'flow': self.flow()}).encode()
        for base, token, expected in ((self.base, self.token, 405), (self.ingest_base, '', 401),
                                      (self.ingest_base, 'wrong-token', 401)):
            request = Request(base + '/api/predict', data=body,
                headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
            with self.assertRaises(HTTPError) as ctx:
                self.opener.open(request, timeout=3)
            self.assertEqual(ctx.exception.code, expected)
            ctx.exception.close()
        self.assertEqual(self.app.received, 0)
        request = Request(self.ingest_base + '/', headers={'Authorization': 'Bearer ' + self.token})
        with self.assertRaises(HTTPError) as ctx:
            self.opener.open(request, timeout=3)
        self.assertEqual(ctx.exception.code, 404)
        ctx.exception.close()

    def test_sensor_heartbeat_does_not_run_model(self):
        status, raw, _ = self.request('/api/heartbeat', {'sensor_id': 'ddp-node-1', 'source': 'csv_replay'})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)['sensor_id'], 'ddp-node-1')
        self.assertEqual(self.app.received, 0)
        self.assertEqual(self.request('/api/heartbeat', {'sensor_id': '<script>'})[0], 422)
        self.assertEqual(self.request('/api/heartbeat', {'sensor_id': 'ddp-node-1', 'status': 'bad'})[0], 422)

    def open_stream(self, last_event_id=None):
        headers = {'Accept': 'text/event-stream'}
        if last_event_id:
            headers['Last-Event-ID'] = last_event_id
        return self.opener.open(Request(self.base + '/api/stream', headers=headers), timeout=3)

    def stream_event(self, response):
        event = {}
        while True:
            line = response.readline()
            if not line:
                self.fail('SSE connection closed before event')
            line = line.decode('utf-8').rstrip('\r\n')
            if not line:
                if 'data' in event:
                    event['data'] = json.loads(event['data'])
                    return event
                event = {}
            elif ':' in line:
                key, value = line.split(':', 1)
                event[key] = value.lstrip()

    def test_sse_pushes_node1_heartbeat_and_inference(self):
        with self.open_stream() as response:
            self.assertIn('text/event-stream', response.headers['Content-Type'])
            self.assertEqual(response.headers['X-Accel-Buffering'], 'no')
            initial = self.stream_event(response)
            self.assertEqual(initial['event'], 'snapshot')
            self.assertEqual(initial['data']['total'], 0)
            self.request('/api/heartbeat', {'sensor_id': 'ddp-node-1', 'source': 'csv_replay'})
            sensor = self.stream_event(response)
            self.assertEqual(sensor['data']['sensors'][0]['sensor_id'], 'ddp-node-1')
            self.assertEqual(sensor['data']['total'], 0)
            started = time.monotonic()
            self.request('/api/predict', {'flow': self.flow(10), 'flow_id': 'stream-1',
                                         'sensor_id': 'ddp-node-1', 'source': 'csv_replay'})
            pushed = self.stream_event(response)
            self.assertEqual(pushed['data']['total'], 1)
            self.assertEqual(pushed['data']['detections'][0]['predicted_class'], 'DoS')
            self.assertEqual(pushed['data']['class_totals']['DoS'], 1)
            self.assertEqual(pushed['data']['sensors'][0]['accepted'], 1)
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertNotEqual(initial['id'], pushed['id'])
            self.assertEqual(self.request('/api/schema')[0], 200)

    def test_sse_reconnect_restores_snapshot_without_duplicate_counts(self):
        payload = {'flow': self.flow(), 'flow_id': 'reconnect-1', 'sensor_id': 'ddp-node-1'}
        self.request('/api/predict', payload)
        with self.open_stream() as response:
            first = self.stream_event(response)
            self.assertEqual(first['data']['total'], 1)
        self.request('/api/predict', {'flow': self.flow(10), 'flow_id': 'reconnect-2', 'sensor_id': 'ddp-node-1'})
        # Browser reconnects with an old Last-Event-ID; current snapshot recovers gaps.
        with self.open_stream(first['id']) as response:
            restored = self.stream_event(response)['data']
            self.assertEqual(restored['total'], 2)
            self.assertEqual((restored['normal'], restored['attacks']), (1, 1))
            self.assertEqual(len(restored['detections']), 2)
            self.assertEqual(restored['detections'][0]['flow_id'], 'reconnect-2')
            self.request('/api/predict', payload)
            retried = self.stream_event(response)['data']
            self.assertEqual(retried['total'], 2)
            self.assertEqual(sum(retried['class_totals'].values()), 2)

    def test_sse_fans_out_to_multiple_dashboards(self):
        with self.open_stream() as first, self.open_stream() as second:
            self.stream_event(first)
            self.stream_event(second)
            self.request('/api/predict', {'flow': self.flow(10)})
            a, b = self.stream_event(first), self.stream_event(second)
            self.assertEqual(a['id'], b['id'])
            self.assertEqual(a['data']['total'], 1)
            self.assertEqual(a['data']['detections'][0]['detection_id'], b['data']['detections'][0]['detection_id'])

    def test_stream_idle_heartbeat_and_shutdown(self):
        kind, ping = self.app.stream_update(self.app.revision, timeout=.01)
        self.assertEqual(kind, 'heartbeat')
        self.assertIsInstance(ping['server_time'], float)
        separate = Application(self.root / 'data.npz', self.root / 'best.pt')
        result = []
        waiter = threading.Thread(target=lambda: result.append(separate.stream_update(separate.revision, timeout=10)))
        waiter.start()
        separate.stop_streams()
        waiter.join(timeout=1)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(result, [('close', None)])

    def test_dashboard_and_import_without_cli_side_effects(self):
        status, body, headers = self.request('/')
        self.assertEqual(status, 200)
        self.assertIn('text/html', headers['Content-Type'])
        self.assertIn('/api/stream', body.decode())
        result = subprocess.run([sys.executable, '-c', 'import archive.distributed_training_starter.web_demo'],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
