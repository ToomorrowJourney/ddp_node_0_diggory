"""Run on node 0 to copy and start the CSV monitor on node 1 using SSH."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

REMOTE = r'''
import json
from pathlib import Path
import socket
import subprocess
import sys
from urllib.request import Request, build_opener, ProxyHandler
root = Path.home() / 'unsw-monitor'
mode = sys.argv[1]
if mode == 'port':
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        print(probe.getsockname()[1])
    raise SystemExit(0)
url = sys.argv[2]
token = (root / 'ingest.token').read_text().strip()
try:
    req = Request(url + '/health', headers={'Authorization': 'Bearer ' + token})
    with build_opener(ProxyHandler({})).open(req, timeout=5) as response:
        assert json.load(response)['status'] == 'ok'
except Exception as error:
    print('Node 1 cannot reach ingest: ' + str(error), file=sys.stderr)
    raise SystemExit(75)
if mode == 'check':
    print('Node 1 authenticated ingest: OK')
    raise SystemExit(0)
pidfile = root / 'monitor.pid'
if pidfile.exists():
    try:
        old_pid = int(pidfile.read_text().strip())
        cmdline = Path(f'/proc/{old_pid}/cmdline').read_bytes()
        if b'node_monitor.py' in cmdline:
            print(json.dumps({'status':'already_running', 'pid':old_pid}))
            raise SystemExit(0)
    except (OSError, ValueError):
        pass
with (root / 'monitor.log').open('a') as log:
    process = subprocess.Popen([sys.executable, str(root / 'node_monitor.py'),
        '--url', url, '--token-file', str(root / 'ingest.token'),
        '--csv', str(root / 'monitor_demo.csv'), '--sensor-id', 'ddp-node-1',
        '--interval', sys.argv[3], '--loop'], cwd=root, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
pidfile.write_text(str(process.pid) + '\n')
print(json.dumps({'status':'started', 'pid':process.pid, 'url':url, 'log':str(root / 'monitor.log')}))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key', type=Path, default=Path.home() / '.ssh/ddp_sync_ed25519')
    parser.add_argument('--interval', type=float, default=2.)
    args = parser.parse_args()
    if not 0.1 <= args.interval <= 3600:
        parser.error('interval must be between 0.1 and 3600 seconds')
    root = Path(__file__).resolve().parents[2]
    runtime = root / 'archive/distributed_training_starter/outputs/web_runtime'
    host = 'ddp-canh@172.31.27.44'
    if Path('/tmp/unsw-monitor-agent.sock').exists():
        os.environ.setdefault('SSH_AUTH_SOCK', '/tmp/unsw-monitor-agent.sock')
    options = ['-i', str(args.key), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
               '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3']
    ssh = ['ssh', *options, host]
    try:
        check = subprocess.run([*ssh, 'hostname'], capture_output=True, text=True, timeout=15)
        if check.returncode:
            print(check.stderr.strip(), file=sys.stderr)
            print('Node 1 has not started. Unlock the encrypted SSH key using ssh-add, or check authorization; see web.md.', file=sys.stderr)
            return 1
        print('Remote host:', check.stdout.strip(), flush=True)
        subprocess.run([*ssh, 'mkdir -p ~/unsw-monitor && chmod 700 ~/unsw-monitor'], check=True, timeout=15)
        files = [root / 'archive/distributed_training_starter/node_monitor.py',
                 runtime / 'monitor_demo.csv', runtime / 'ingest.token']
        for path in files:
            if not path.is_file():
                raise ValueError('Missing prepared artifact: ' + str(path))
        subprocess.run(['scp', *options, *map(str, files), host + ':unsw-monitor/'], check=True, timeout=30)
        subprocess.run([*ssh, 'chmod 600 ~/unsw-monitor/ingest.token'], check=True, timeout=15)

        def remote(mode, url='', interval='2'):
            command = shlex.join(['python3', '-', mode, url, interval])
            return subprocess.run([*ssh, command], input=REMOTE, capture_output=True, text=True, timeout=20)

        url = 'http://172.31.31.153:8002'
        health = remote('check', url)
        if health.returncode:
            # SSH reverse forwarding avoids requiring a new inbound cloud rule.
            print('Private API unavailable; establishing SSH reverse forwarding.', flush=True)
            chosen = remote('port')
            chosen.check_returncode()
            remote_port = int(chosen.stdout.strip())
            with (runtime / 'node1_tunnel.log').open('a') as log:
                tunnel = subprocess.Popen(['ssh', *options, '-o', 'ExitOnForwardFailure=yes',
                    '-N', '-R', f'127.0.0.1:{remote_port}:172.31.31.153:8002', host],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            (runtime / 'node1_tunnel.pid').write_text(str(tunnel.pid) + '\n')
            url = f'http://127.0.0.1:{remote_port}'
            time.sleep(.5)
            health = remote('check', url)
            if health.returncode:
                tunnel.terminate()
                print(health.stderr.strip(), file=sys.stderr)
                raise ValueError('Node 1 still cannot reach ingest; inspect node1_tunnel.log')
        print(health.stdout.strip(), flush=True)
        started = remote('start', url, str(args.interval))
        started.check_returncode()
        print(started.stdout.strip(), flush=True)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print('Cannot start node 1 monitor: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
