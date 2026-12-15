# BeeBop

BeeBop is your 8-servo quadruped. It learns to trot with reinforcement learning (PPO) in a MuJoCo simulation of its
own CAD, then runs the trained policy on its Raspberry Pi.

![BeeBop in MuJoCo](beebop_mujoco.png)

## How your robot fits together

```
 Your PC (training)            Your Mac (dev station)               Your robot
 MuJoCo + PPO                  sim viewer, dashboard, deploy        Raspberry Pi 4B
 trot_env.py, train.py ──.npz──▶ pi/dashboard.py, deploy.sh ──SSH──▶ pi/robot.py + pi_policy.py
                                                                      ├─ USB ─▶ BusLinker V3 ─▶ TTL bus ─▶ 8x HTD-35H servos
                                                                      ├─ I2C ─▶ MPU6050 IMU
                                                                      └─ SPI ─▶ 2" ST7789 LCD (eyes)
```

- **Sim:** `beebop.xml` is your robot generated from its CAD (`make_xml.py`). It models:
  - the full push-rod knee linkage as a closed loop;
  - your servos' torque and speed limits;
  - your IMU.
- **Policy:** PPO (stable-baselines3), MLP 32 → 256 → 256 → 8 (ELU), running at 50 Hz.
  - **Inputs:** your robot's tilt, gyro, 8 servo angles and speeds, its last action, and a trot clock.
  - **Outputs:** 8 servo targets, each your standing pose + 0.5 rad × action.
  - **Gait:** a 0.5 s trot stride, targeting 0.15 m/s.
  - **Your robot's policy:** `policies/trot_gentle_6M` keeps every servo's motor current under 50 % of stall 95 % of
    the time in the sim.
- **On your robot:** the policy runs in plain numpy (0.24 ms per step on your Pi; no torch or MuJoCo needed).
  `pi/robot.py` handles your servo bus, IMU filter, calibration, safety stops and logging.
- **Your BusLinker runs no code:** a USB-to-serial bridge (CH340) onto the half-duplex servo bus. `pi/robot.py` speaks
  the Hiwonder bus-servo protocol through it.
- **Bus timing:** 3.6 ms per servo read; all 8 read + write: about 40 ms, over the 20 ms control period. See [pi/BUS_TIMING_2026-12-14.md](pi/BUS_TIMING_2026-12-14.md).

## Your hardware

| Part | Details |
|---|---|
| Actuators | 8 × Hiwonder HTD-35H bus servos (IDs 1–8): 35 kg·cm (3.43 N·m) stall at 11.1 V, 0.18 s / 60°, 240° range, 64 g each |
| Legs | Planar, hip + knee per leg. Your knee servo drives the shin through a 20 mm crank and a 65 mm M2 push rod. Thigh 96 mm, shin 135 mm, 25 mm ball feet with neoprene bands |
| Compute | Raspberry Pi 4B (Debian 13, Python 3.13) |
| Servo interface | Hiwonder BusLinker V3 (USB, 115200 baud); your front 4 and rear 4 servos daisy-chained on its two ports |
| IMU | MPU6050 (GY-521), I2C 0x68; mount it with X forward, Y left, Z up |
| Screen | Waveshare 2" ST7789 LCD (240 × 320, SPI); shows your Pi's IP at boot, then blinking eyes |
| Power | 3S 2200 mAh LiPo → BusLinker (servos); 3S 650 mAh LiPo → LM2596 buck at 5.2 V → Pi |
| Frame | 3D-printed PLA: front/rear chassis, lids, electronics rack, thighs, shins, hip brackets; 4 PLA servo support rods (12 mm OD; front 92.2 mm, rear 50.7 mm); MF52ZZ bearings (2 × 5 × 2.5 mm) at the pivots; M2 heat-set inserts with M2 × 8 / M2 × 12 screws |
| Size | Body about 391 × 178 × 105 mm; hip axles 234 mm above the floor when standing |
| Weight | About 1.9 kg estimated: servos 512 g, batteries 225 g, Pi 50 g, prints about 1 kg. The sim model is 3.15 kg because `masses.csv` counts your prints as solid PLA, so weigh your parts and put the grams there |

Wiring on your Pi (physical pins):
- **LCD:** VCC 1, GND 9, RST 13, DIN 19, CLK 23, BL 12, DC 22, CS 24.
- **IMU:** VCC 17, GND 14, SDA 3, SCL 5.
- **5 V in:** pin 2 (5 V) and pin 6 (GND).

## Files

| File | Runs on | What it does for you |
|---|---|---|
| `beebop.xml`, `meshes/` | PC / Mac | Your robot's MuJoCo model (meshes are for looks; contact uses simple shapes) |
| `make_xml.py`, `links.py`, `parts.json`, `masses.csv`, `links.json`, `joints.json`, `pose_map.json` | PC | Model sources: part poses, masses, link inertias, joint limits, CAD clearance map. Rerun `make_xml.py` after you edit `masses.csv` |
| `trot_env.py` | PC | Training environment: what your robot senses, what it controls, how it's scored, falls, sensor noise |
| `train.py` | PC | PPO training (stable-baselines3) |
| `watch.py`, `view.py` | PC / Mac | Watch a policy walk / move the bare model with sliders (`mjpython` on macOS) |
| `torque_report.py` | PC / Mac | Per-servo torque table for any policy |
| `pi_policy.py` | Your Pi (and PC to export) | The policy in numpy and the exact 32-number observation builder |
| `policies/` | — | Trained policies; `trot_gentle_6M.npz` is the one your robot runs |
| `pi/robot.py` | Your Pi | Your robot's runtime: `check`, `timing`, `zero`, `sign`, `stand`, `imu`, `walk`, `step`, `limp` (add `--sim` to try it on your Mac) |
| `pi/swing.py` | Your Pi | Slow swing test for one or two of your servos (`python3 swing.py 6 --deg 20`) |
| `pi/agent.py` | Your Pi | Helper the dashboard starts over SSH to read and move your servos |
| `pi/dashboard.py`, `pi/dashboard.html` | Your Mac | Dashboard at http://localhost:8765: a slider per servo and a live 15 s sim walk |
| `pi/sim_hw.py` | Your Mac | MuJoCo stand-in for your servos and IMU, so you can test `robot.py --sim` without the robot |
| `pi/deploy.sh`, `pi/get_logs.sh` | Your Mac | Copy the code and policy to your Pi (`~/rl_robot`) / pull your run logs back |
| `pi/onboard/face.py`, `face.service` | Your Pi (`~`, systemd) | LCD face driver, started at boot |
| `pi/onboard/servo.py` | Your Pi (`~`) | Servo `check`, `boot` test and `home` (all to 500) |
| `pi/onboard/imu_test.py` | Your Pi (`~`) | Raw MPU6050 readout |
| `MODEL.md`, `README_RL_PPO.md`, `HANDOFF_PI.md` | — | Your model's details, training notes, and the sim-to-robot contract (signs, calibration, loop order, safety) |

## Quick start

```bash
# your Mac / PC
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pillow
.venv/bin/mjpython watch.py                          # watch your robot trot in the sim
.venv/bin/python pi/dashboard.py --pi <pi-user>@<pi-ip>   # your dashboard on http://localhost:8765
pi/deploy.sh <pi-user>@<pi-ip>                       # copy the robot code + policy to your Pi

# your Pi (~/rl_robot)
python3 robot.py check                               # read-only: positions, temperatures, battery
python3 robot.py timing                              # your servo bus timing
```
