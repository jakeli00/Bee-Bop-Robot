# Servo bus timing (measured 2026-12-14)

Pi 4B, Python 3.13, BusLinker V3 (CH340, no echo, no latency setting). 0 failed reads in 1600.

| Step | Time |
|---|---|
| 1 position read | 3.6 ms |
| 8 position reads | 28.7 ms |
| 8 moves | about 7 ms on the wire |
| IMU read | 1.7 ms |
| Policy | 0.24-0.7 ms |
| Full cycle, all 8 read | 38-42 ms |

Over the 20 ms loop. Options, each needs a retrain:
- A. 50 Hz, no angle reads: about 9 ms.
- B. 25 Hz, all angles.
- C. 50 Hz, 2 angles per cycle.
- D. Second BusLinker: about 21 ms.
