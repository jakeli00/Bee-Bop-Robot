#!/usr/bin/env python3
"""Dashboard helper on the Pi: {"op": "state"} or {"op": "move", "i", "raw", "ms"}, one JSON line each way."""
import json
import sys

out = sys.stdout
sys.stdout = sys.stderr
import robot as R                      # noqa: E402

hw = R.RealHW(need_imu=False, low_latency=False)
temps, k = [None] * 8, 0
for line in sys.stdin:
    try:
        m = json.loads(line)
    except ValueError:
        continue
    try:
        if m.get("op") == "move":
            sid = R.IDS[int(m["i"])]
            hw.set_load(sid, True)
            hw.move(sid, int(m["raw"]), int(m.get("ms", 120)))
            res = {"ok": True}
        else:
            temps[k % 8] = hw.read_temp(R.IDS[k % 8])
            k += 1
            res = {"ok": True, "raw": [hw.read_pos(s) for s in R.IDS], "temps": temps, "vin": hw.read_vin(1)}
    except Exception as e:
        res = {"ok": False, "err": f"{type(e).__name__}: {e}"}
    out.write(json.dumps(res) + "\n")
    out.flush()
