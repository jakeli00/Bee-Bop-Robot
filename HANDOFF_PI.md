# Running the policy on BeeBop's Pi

## Pi needs
`pi_policy.py`, `trot_gentle_6M.npz`, numpy, pyserial, smbus2. No torch, no MuJoCo.

## Servos
- Order: FL_hip, FL_knee, FR_hip, FR_knee, RL_hip, RL_knee, RR_hip, RR_knee (IDs 1-8).
- Angles in rad from standing. Positive hip: leg forward. Positive knee servo: foot lifts.
- Standing pose: thigh 30° behind vertical, foot under the hip, crank 24° up and back.
- `raw = stand_raw + sign × rad / 0.004189` (0-1000 over 240°).
- Measure `stand_raw` (`robot.py zero`) and `sign` (`robot.py sign`) per servo.
- Limits: hip -1.187 to 1.396 rad, knee servo -1.326 to 2.653 rad. Policy stays within ±0.5.

## Loop (50 Hz)
Read angles → speeds → IMU → stop if tilt > 40° → observation → policy → send targets (20 ms) → advance clock.
First step: last action 0, phase 0. Phase += 0.04 per step.

## Observation (32)
| Slots | Value |
|---|---|
| 0-2 | Tilt: down vector, (0, 0, -1) level |
| 3-5 | Gyro, rad/s × 0.25 |
| 6-13 | Servo angles, rad |
| 14-21 | Servo speeds, rad/s × 0.05 |
| 22-29 | Last action |
| 30-31 | sin, cos of 2π·phase |

## IMU signs
| Robot | Tilt | Gyro |
|---|---|---|
| Level | (0, 0, -1) | 0 |
| Nose down 10° | x = +0.17 | y > 0 |
| Left side up 10° | y = -0.17 | x > 0 |
| Turning left | — | z > 0 |

Tilt = -accel/|accel|, blended with the gyro. Subtract the gyro bias at boot.

## Servo bus
- 115200 8N1, half duplex. Packet: `55 55 ID LEN CMD params CHK`, CHK = ~sum & 0xFF.
- Commands: 1 move, 28 position, 26 temperature, 27 voltage, 31 load/unload.
- Full cycle measured at about 40 ms: see `pi/BUS_TIMING_2026-12-14.md`.

## Safety
- Warn at 55 °C. Stop at 65 °C, tilt > 40°, or < 10.5 V.
- Ctrl+C: ease to standing. Go limp only on a stand or lying down.
- Power up: ramp to standing over 2 s.

## Test order
1. `robot.py check` (read only).
2. `robot.py zero` on a stand.
3. `robot.py sign` on the stand.
4. `robot.py stand`: tilt ≈ (0, 0, -1), gyro ≈ 0.
5. `robot.py imu`: check the sign table.
6. `robot.py walk` on the stand, then 5-10 s on the floor.
