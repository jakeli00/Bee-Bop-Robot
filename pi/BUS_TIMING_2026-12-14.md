# Measured on your robot, 2026-12-14 (use these when you retrain)

Pi 4B, Debian 13 (trixie), Python 3.13.5, numpy 2.2.4, pyserial 3.5. All 8 of your servos answer, IDs 1-8 = policy order,
29-30 C, battery 11.3-11.45 V. BusLinker V3 = **CH340** USB-serial (ch341 driver): no latency timer, so the Linux
low-latency setting changes nothing. Your BusLinker does **not** echo your bytes. 0 failed reads in 1600.

| step | time |
|---|---|
| one POS_READ round trip (request -> whole reply, arrives in one USB packet) | **3.6 ms** |
| 8 POS_READs back to back | **28.7 ms** (33 ms when the previous cycle's moves are still draining) |
| 8 MOVE_TIME_WRITE (80 bytes) | write() returns in 3.0 ms; ~7 ms on the wire; the next read waits for it |
| MPU6050 read (14 bytes, I2C) | 1.7 ms (up to 3.5) |
| policy.act | 0.24-0.7 ms |
| **full sense -> send cycle, all 8 angles read** | **38-42 ms** (p95 38.2) |

**It does not fit the 20 ms loop.** Reading all 8 angles allows at most ~25 Hz.

Your options (each needs a retrain to match):
- **A. 50 Hz, no servo reads in the loop.** The observation drops measured angles and speeds (keep last action, maybe
  the last 2-3 actions). Cycle ~9 ms (IMU 1.7 + policy 0.3 + moves 7). Shortest delay, most slack.
- **B. 25 Hz (CONTROL_DT 0.04), all 8 angles.** Sense -> send ~34 ms, modelled as delay in the sim.
- **C. 50 Hz, 2 angles per cycle round-robin.** Cycle ~16 ms; each servo's angle refreshed every 80 ms (stale).
- **D. Hardware: a second BusLinker** (front and back branches on separate USB ports, read in parallel): ~21-22 ms,
  still just over 20 ms.
