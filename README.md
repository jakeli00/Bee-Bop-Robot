# BeeBop

BeeBop is your 8-servo quadruped. It learns to trot with PPO in MuJoCo, then runs the policy on its Raspberry Pi.

![BeeBop in MuJoCo](beebop_mujoco.png)

## Architecture

```
PC: train (trot_env.py, train.py) ─▶ Mac: sim, dashboard, deploy ─SSH─▶ Pi: robot.py + pi_policy.py
                                                                         ├─ USB ─▶ BusLinker ─▶ 8x HTD-35H
                                                                         ├─ I2C ─▶ MPU6050
                                                                         └─ SPI ─▶ ST7789 LCD
```

- Policy: MLP 32 → 256 → 256 → 8, 50 Hz, 0.15 m/s trot. Numpy on the Pi, 0.24 ms per step.
- BusLinker runs no code; it bridges USB to the servo bus.

## Hardware

| Part | Spec |
|---|---|
| Servos | 8 × Hiwonder HTD-35H, 35 kg·cm (3.43 N·m) at 11.1 V, 0.18 s/60°, 240°, 64 g |
| Legs | Hip + knee per leg; knee via 20 mm crank + 65 mm M2 push rod; thigh 96 mm, shin 135 mm, 25 mm ball feet |
| Compute | Raspberry Pi 4B |
| Servo bus | Hiwonder BusLinker V3 (CH340, 115200 baud), front and rear servos on its two ports |
| IMU | MPU6050, I2C 0x68, X forward, Y left, Z up |
| Screen | Waveshare 2" ST7789 LCD, SPI: IP at boot, then eyes |
| Power | 3S 2200 mAh → servos; 3S 650 mAh → LM2596 (5.2 V) → Pi |
| Frame | PLA prints, PLA rods (12 mm OD), MF52ZZ bearings, M2 heat-set inserts, M2 × 8/12 screws |
| Size | Body 391 × 178 × 105 mm; hips 234 mm off the floor |
| Weight | About 1.9 kg (sim: 3.15 kg, solid-PLA estimate) |

Pi pins: LCD VCC 1, GND 9, RST 13, DIN 19, CLK 23, BL 12, DC 22, CS 24. IMU VCC 17, GND 14, SDA 3, SCL 5. 5 V in: 2, GND 6.

## Files

| File | Does | Needs |
|---|---|---|
| `beebop.xml`, `meshes/` | MuJoCo model | mujoco |
| `make_xml.py` | Rebuild `beebop.xml` (masses, inertias) | `parts.json`, `masses.csv`, `joints.json`, meshes |
| `parts.json`, `masses.csv`, `joints.json` | Part poses, grams, leg geometry and limits | — |
| `trot_env.py` | Training environment | mujoco, gymnasium |
| `train.py` | PPO training | stable-baselines3, torch |
| `watch.py` | Watch a policy walk; `--bare` for joint sliders | mujoco (`mjpython` on macOS) |
| `torque_report.py` | Servo torque table | a policy `.zip` |
| `pi_policy.py` | Policy + observation in numpy | numpy, `.npz` (SB3 only to export) |
| `policies/` | `trot_gentle_6M`: `.zip` for the sim, `.npz` for the robot | — |
| `pi/robot.py` | Robot runtime: check, timing, zero, sign, stand, imu, walk, step, swing, limp, agent | Pi, pyserial, smbus2, numpy |
| `pi/dashboard.py` | Servo sliders + live sim walk, localhost:8765 | Mac, mujoco, pillow, SSH key |
| `pi/sim_hw.py` | Fake servos and IMU for `robot.py --sim` | mujoco |
| `pi/calib.json` | Your robot's standing pose and servo directions (latest). Dashboard "Save as standing pose" rewrites it | `robot.py sign`, then the dashboard or `robot.py zero` |
| `pi/pi.sh` | Copy code to the Pi / pull logs | SSH |
| `pi/onboard/face.py`, `face.service` | LCD eyes at boot | spidev, gpiozero, pillow, SPI on |

## Quick start

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pillow
.venv/bin/mjpython watch.py                               # sim walk
.venv/bin/python pi/dashboard.py --pi <pi-user>@<pi-ip>   # dashboard
pi/pi.sh deploy <pi-user>@<pi-ip>                         # code to the Pi
ssh <pi-user>@<pi-ip> "cd rl_robot && python3 robot.py check"
```

## Model
- 17 bodies: body (free joint); per leg a thigh, shin, knee crank and push rod closing the knee loop.
- Servos: position control, 3.43 N·m stall, 5.8 rad/s. Contact: foot spheres, leg capsules, body box.
- Frame x forward, y left, z up; mm except MuJoCo (m). Angles: 0 = standing.
- Limits: hip -68° to +80°, knee servo -76° to +152° (hip-dependent), knee -121° to +42°.
- Estimates: solid-PLA prints, servo kp 30, armature 0.005. Weigh parts, edit `masses.csv`, rerun `make_xml.py`.

## Training
- Reward: 0.15 m/s, trot clock, upright, straight, smooth, low torque.
- Torque goal: each servo under 50 % of stall 95 % of the time. `trot_gentle_6M`: worst servo 4.4 %.
- `python train.py --resume policies/trot_gentle_6M.zip --std 0.03 --steps 5000000 --name my_run`
- `python pi_policy.py --policy <zip>` exports the `.npz`. Fewer than 16 cores: `--envs 8`.

## Robot contract
- Servo order: FL_hip, FL_knee, FR_hip, FR_knee, RL_hip, RL_knee, RR_hip, RR_knee (IDs 1-8).
- Positive hip: leg forward. Positive knee servo: foot lifts. Target = standing + 0.5 rad × action.
- Standing: thigh 30° behind vertical, foot under the hip, crank 24° up and back.
- `raw = stand_raw + sign × rad / 0.004189`. `robot.py zero` sets `stand_raw`, `robot.py sign` sets `sign`.
- Moved hardware: set legs standing with the dashboard sliders, click Save as standing pose. Or `robot.py zero FL`.
- Observation (32): tilt 3, gyro × 0.25 3, angles 8, speeds × 0.05 8, last action 8, sin/cos clock 2.
- IMU check: level → tilt (0, 0, -1); nose down → tilt x > 0; left side up → tilt y < 0; turn left → gyro z > 0.
- Stops: tilt > 40° or < 10.5 V. Warns at 55 °C, no heat stop. Ctrl+C eases to standing.
- Test order: check → zero → sign → stand → imu → walk on a stand → 5-10 s on the floor.

## Bus timing (measured)
- 3.6 ms per servo read; 8 reads 28.7 ms; 8 moves about 7 ms; full cycle 38-42 ms, over the 20 ms loop.
- Fixes, each needs a retrain: 50 Hz without angle reads, 25 Hz with all reads, or 2 reads per cycle.
