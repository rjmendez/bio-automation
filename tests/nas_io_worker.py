"""A process that loops NasIoGate.acquire(stage) a fixed number of times against one shared gate file: the other half of tests/test_nas_io.py's
cross-process test. Not a test module. argv: db stage iters hold_s out_json. Writes [{wait, enter, exit}, ...] (wall-clock seconds).

A fixed iteration count (not a wall-clock duration) keeps the test deterministic under load: a busy machine makes each process slower, never
makes it do fewer rounds, so the slot-cap and priority-ordering invariants are measured over the same number of rounds every run.
"""
from __future__ import annotations

import json
import sys
import time

from bio_automation.nas_io import NasIoGate

db, stage, iters, hold_s, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
gate = NasIoGate(db, 2, poll_s=0.01)
records = []
for _ in range(iters):
    with gate.acquire(stage) as waited:
        entered = time.time()
        time.sleep(hold_s)
        left = time.time()
    records.append({"wait": waited, "enter": entered, "exit": left})
with open(out, "w", encoding="utf-8") as f:
    json.dump(records, f)
