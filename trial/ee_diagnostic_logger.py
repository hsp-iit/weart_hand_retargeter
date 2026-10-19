#!/usr/bin/env python3
"""Record WiLoR EE diagnostics on a dedicated UDP port. Ctrl+C closes log."""
import argparse
import datetime as dt
import json
import socket
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, default=5008)
p.add_argument('--host', default='127.0.0.1')
p.add_argument('--out', default=None)
a = p.parse_args()
path = Path(a.out or ('ee_log_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '.jsonl'))
path.parent.mkdir(parents=True, exist_ok=True)
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind((a.host,a.port))
s.settimeout(1.0)
print(f'Listening UDP {a.host}:{a.port} -> {path}',flush=True)
n=0
try:
    with path.open('w', buffering=1) as f:
        while True:
            try: b,addr=s.recvfrom(65535)
            except socket.timeout: continue
            try: msg=json.loads(b)
            except (ValueError,UnicodeDecodeError): continue
            msg['logger_monotonic_s']=time.monotonic()
            f.write(json.dumps(msg,separators=(',',':'))+'\n')
            n+=1
            if n%100==0: print(f'{n} frames | latest status: {msg.get("status")}',flush=True)
except KeyboardInterrupt:
    pass
finally:
    s.close()
    print(f'Saved {n} frames to {path}',flush=True)
