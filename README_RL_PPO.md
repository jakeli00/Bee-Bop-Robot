# BeeBop's trot policy (PPO)

## Policies
| Policy | Use | 10 s walk | Torque |
|---|---|---|---|
| `trot_gentle_6M` (`.zip` + `.npz`) | Runs on the robot | 146 cm, no falls | Goal met |
| `trot_straight_part2` | Straight one, hard on servos | 150 cm | Too high |

## Torque goal
Every servo under 50 % of stall 95 % of the time. Check with `python torque_report.py`.

| Policy | Current RMS | Worst servo over 50 % |
|---|---|---|
| Standing | 11 % | 0 % |
| `trot_straight_part2` | 29 % | 35.6 % |
| `trot_gentle_6M` | 22 % | 4.4 % |

## Commands
```bash
python trot_env.py                    # env tests
python train.py --resume policies/trot_gentle_6M.zip --std 0.03 --steps 5000000 --name my_run
mjpython watch.py [--noise]           # watch (macOS needs mjpython)
python pi_policy.py --policy <zip>    # export .npz for the Pi
```
Fewer than 16 cores: add `--envs 8`.

## Robot interface
- 50 Hz. Target = standing + 0.5 rad × action.
- Order: FL_hip, FL_knee, FR_hip, FR_knee, RL_hip, RL_knee, RR_hip, RR_knee.
- Observation (32): tilt 3, gyro×0.25 3, angles 8, speeds×0.05 8, last action 8, clock 2.

## Next
- 0.30 m/s: TARGET_SPEED 0.30, GAIT_PERIOD 0.4, about 20M steps.
- Retrain with the real bus delay and a turn command.
