# RL PPO: BeeBop's trot policy (MuJoCo + stable-baselines3)

Everything you need to run the simulation, watch the trained policies, keep training, and run the policy on your
robot's Pi. MODEL.md describes your MuJoCo model itself. **HANDOFF_PI.md** is your guide for running it on the real
robot.

## Your policies
| policy | use | 10 s walk | 30 s walk: sideways / heading | servo torque |
|---|---|---|---|---|
| `policies/trot_gentle_6M.zip` (+ `.npz` for your Pi) | **the one your robot runs** | 146 cm, no falls | 49 cm / 12 deg left | goal met (below) |
| `policies/trot_straight_part2.zip` | sim only: straight one, hard on servos | 150 cm | 1.7 cm / -2.3 deg | too high |
| `trot_gentle.zip` (not in this repo) | sim only (end of the torque run) | 153 cm | 211 cm / 54 deg left | goal met |
| `trot.zip` (not in this repo) | run 1 | 150 cm | curves left | too high |

All four walk 0.15 m/s, no falls, perfect or noisy sensors.

## Step 10: your servo torque limit
**Goal:** in normal walking, every one of your servos stays under 50 % of its stall torque at least 95 % of the
time, so none of them overheat.

**What changed:** `trot_env.py` now records every servo's torque every 2 ms. Two penalties use it:
- `effort` (-0.5): load squared;
- `overload` (-0.1): grows fast above 45 % of stall.

`train.py --std` resets the exploration noise when you fine-tune. The run:
`python train.py --resume policies/trot_straight_part2.zip --std 0.03 --steps 15000000 --name trot_gentle`
(2.4 h on a 16-core PC).
- Improved until about 6-10M steps.
- After that, heading got worse.
- Pick: `trot_gentle_6M.zip` (6M checkpoint), first to meet the goal, straightest that does.

**Measuring it** (`python torque_report.py`, 30 s walk):
- *command* = |actuator force| / stall, your servo's drive signal.
- *current* = |actuator force - damping x speed| / stall.
  - The sim's servo damping (0.59 = stall torque / top speed) is the motor's back-EMF.
  - *Current* = torque the motor current makes. It heats your servos.
  - Fast unloaded swing: big drive signal, little current.

| policy | current: RMS | current: worst servo, time over 50 % | command: worst servo, time over 50 % |
|---|---|---|---|
| standing still | 11 % | 0 % | 0 % |
| trot_straight_part2 (before) | 29 % | 35.6 % (FR_knee) | 66 % |
| **trot_gentle_6M** | **22 %** | **4.4 % (FR_hip): goal met** | 40 % |

Noisy sensors: same 4.4 %. Stricter *command* measure: not met yet. Front-left knee drive signal over 50 % for 40 % of the time.

## Files
| File | What it does for you |
|---|---|
| `trot_env.py` | Your training environment (Steps 1-7, 10): observations, actions, reward (with the torque terms), falls, sensor noise. `python trot_env.py` runs its tests. |
| `train.py` | Step 8: PPO training. `python train.py --resume policies/trot_gentle_6M.zip --std 0.03 --steps 5000000 --name my_run` |
| `watch.py` | Step 9a: watch a policy walk in the viewer (default: trot_gentle_6M). |
| `pi_policy.py` | Step 9b: the policy in numpy for your Pi, plus the exact observation builder. `python pi_policy.py --policy <zip>` makes the `.npz` and checks it. |
| `torque_report.py` | Step 10b: per-servo torque table and the 50 % goal check for any policy. |
| `HANDOFF_PI.md` | How you run the policy on your real robot. |
| `beebop.xml` + `meshes/` | Your MuJoCo model (keep them together). |
| `view.py` | Opens the bare model with servo sliders. |
| the rest | Model sources (see MODEL.md). |

## Setup on your Mac
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
On macOS you must start the MuJoCo viewer with `mjpython` (it comes with the mujoco package), not `python`:
```
mjpython watch.py                     # your robot's policy (trot_gentle_6M)
mjpython watch.py --noise             # with sensor noise like your real IMU
mjpython watch.py --policy policies/trot_straight_part2.zip
mjpython view.py
```
Training, `pi_policy.py` and `torque_report.py` work with plain `python`. If your computer has fewer than 16 cores,
train with fewer robots, e.g. `python train.py --envs 8 ...`.

## Key facts for your real robot (details in HANDOFF_PI.md)
- **Control:** 50 Hz. Action = 8 numbers in -1..1, servo target = your standing pose + 0.5 rad x action.
- **Servo order:** FL_hip, FL_knee_servo, FR_hip, FR_knee_servo, RL_hip, RL_knee_servo, RR_hip, RR_knee_servo.
- **Angles:** 0 = your standing pose. Positive hip = leg swings forward; positive knee servo = foot lifts.
- **Observation (32):** tilt (3), gyro x 0.25 (3), servo angles (8), servo speeds x 0.05 (8), last action (8),
  clock sin/cos (2).
- **Trot clock:** 0.5 s stride, FL+RR and FR+RL step together.

## Your next steps
- **Faster walking (30 cm/s):** TARGET_SPEED 0.30 and GAIT_PERIOD 0.4. Keep the heading and torque terms, about
  20M steps.
- **Overload penalty:** possibly switch it to the *current* measure, since that's what heats your servos.
- **Heading control on your Pi:** retrain with a turn command in the observation.
- **Servo model and delay:** tune kp, armature and the loop delay from your real-robot measurements.
