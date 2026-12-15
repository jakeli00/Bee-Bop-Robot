#!/usr/bin/env python3
"""Slow swing test for one or two servos around position 500.

  python3 swing.py 5 7
  python3 swing.py 6 --deg 20
"""
import argparse
import csv
import os
import time
from robot import Bus, HERE

p = argparse.ArgumentParser()
p.add_argument("ids", type=int, nargs="+", help="one or two servo IDs")
p.add_argument("--center", type=int, default=500, help="swing around this position (default 500, so runs don't creep)")
p.add_argument("--amp", type=int, default=48, help="servo units each way (48 = 11.5 deg)")
p.add_argument("--deg", type=float, default=None, help="swing each way in degrees (overrides --amp)")
p.add_argument("--period", type=float, default=3.0, help="seconds per back-and-forth")
p.add_argument("--cycles", type=int, default=3)
a = p.parse_args()
amp = round(a.deg / 0.24) if a.deg is not None else a.amp
amp = max(5, min(amp, 125))
half_ms = int(a.period * 1000 / 2)

b = Bus(low_latency=False)


def pos(sid):
    r = b.ask(sid, 28, 2)
    return None if r is None else int.from_bytes(r, "little", signed=True)


def move(sid, raw, ms):
    b.ser.write(b.move_frame(sid, raw, ms))
    b.ser.flush()


if len(a.ids) == 1:
    a.ids = a.ids * 2
i1, i2 = a.ids
solo = i1 == i2
p1, p2 = pos(i1), pos(i2)
if p1 is None or p2 is None:
    raise SystemExit(f"no answer from ID {i1 if p1 is None else i2}")
c1 = c2 = min(max(a.center, 300), 700)
for sid in set(a.ids):
    move(sid, c1, 1000)
time.sleep(1.1)
print(f"ID {i1} was at {p1}" + ("" if solo else f", ID {i2} at {p2}") + f"; centred on {c1}; swinging +-{amp} units ({amp * 0.24:.1f} deg), {a.period:g} s per swing")
rows, t0 = [], time.monotonic()


def watch(sec, label):
    t_end = time.monotonic() + sec
    while time.monotonic() < t_end:
        rows.append([round(time.monotonic() - t0, 3), label, pos(i1), pos(i2)])
        time.sleep(0.02)


try:
    if solo:
        for k in range(a.cycles):
            for s_ in (+1, -1):
                move(i1, c1 + s_ * amp, half_ms)
                watch(half_ms / 1000, f"{i1} {'+' if s_ > 0 else '-'}")
    for sid, c in (() if solo else ((i1, c1), (i2, c2))):
        print(f"ID {sid} alone: + {amp} units ...")
        move(sid, c + amp, half_ms)
        watch(half_ms / 1000 + 0.4, f"{sid} +")
        move(sid, c, half_ms)
        watch(half_ms / 1000 + 0.4, f"{sid} back")
    if not solo:
        print(f"both together, same raw direction, {a.cycles} swings ...")
    for k in range(0 if solo else a.cycles):
        for s in (+1, -1):
            move(i1, c1 + s * amp, half_ms)
            move(i2, c2 + s * amp, half_ms)
            watch(half_ms / 1000, f"both {'+' if s > 0 else '-'}")
except KeyboardInterrupt:
    print("\nstopped")
finally:
    move(i1, c1, 1000)
    move(i2, c2, 1000)
    time.sleep(1.1)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    path = os.path.join(HERE, "logs", f"swing_{i1}_{i2}_{time.strftime('%Y%m%d-%H%M%S')}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "phase", f"pos_{i1}", f"pos_{i2}"])
        w.writerows(rows)
    ok = [r for r in rows if r[2] is not None and r[3] is not None]
    print(f"back at centre; ID {i1} ranged {min(r[2] for r in ok)}-{max(r[2] for r in ok)}, "
          f"ID {i2} {min(r[3] for r in ok)}-{max(r[3] for r in ok)} (commanded {c1 - amp}-{c1 + amp} / {c2 - amp}-{c2 + amp}); "
          f"log {path}")
