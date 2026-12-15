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
- Bus limit: 3.6 ms per servo read, about 40 ms per full cycle ([pi/BUS_TIMING_2026-12-14.md](pi/BUS_TIMING_2026-12-14.md)).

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
| `make_xml.py`, `links.py` | Rebuild `beebop.xml` | `parts.json`, `masses.csv`, `joints.json`, meshes |
| `parts.json`, `masses.csv`, `joints.json`, `links.json`, `pose_map.json` | Part poses, grams, leg geometry, inertias, CAD clearances | — |
| `trot_env.py` | Training environment | mujoco, gymnasium |
| `train.py` | PPO training | stable-baselines3, torch |
| `watch.py`, `view.py` | Watch a policy / move joints by slider | mujoco (`mjpython` on macOS) |
| `torque_report.py` | Servo torque table | a policy `.zip` |
| `pi_policy.py` | Policy + observation in numpy | numpy, `.npz` (SB3 only to export) |
| `policies/` | Trained policies; robot runs `trot_gentle_6M.npz` | — |
| `pi/robot.py` | Robot runtime: check, timing, zero, sign, stand, imu, walk, step, limp | Pi, pyserial, smbus2, numpy |
| `pi/swing.py` | Slow swing test, 1-2 servos | Pi, pyserial |
| `pi/agent.py` | Servo helper for the dashboard | Pi, `robot.py` |
| `pi/dashboard.py`, `.html` | Servo sliders + live sim walk, localhost:8765 | Mac, mujoco, pillow, SSH key |
| `pi/sim_hw.py` | Fake servos and IMU for `robot.py --sim` | mujoco |
| `pi/deploy.sh`, `pi/get_logs.sh` | Copy code to the Pi / pull logs | SSH |
| `pi/onboard/face.py`, `face.service` | LCD eyes at boot | spidev, gpiozero, pillow, SPI on |
| `pi/onboard/servo.py` | Servo check, boot test, home | pyserial |
| `pi/onboard/imu_test.py` | Raw IMU readout | smbus, I2C on |
| `MODEL.md`, `README_RL_PPO.md`, `HANDOFF_PI.md` | Model notes, training notes, robot contract | — |

## Quick start

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pillow
.venv/bin/mjpython watch.py                               # sim walk
.venv/bin/python pi/dashboard.py --pi <pi-user>@<pi-ip>   # dashboard
pi/deploy.sh <pi-user>@<pi-ip>                            # code to the Pi
ssh <pi-user>@<pi-ip> "cd rl_robot && python3 robot.py check"
```
