# Handoff: run the trot policy on BeeBop (Raspberry Pi)

Run the policy on your robot's Pi over SSH. Values come from the MuJoCo sim and the CAD.

## 1. What your Pi needs

- `pi_policy.py` and `policies/trot_gentle_6M.npz` (299 KB). Python 3 + numpy only: no torch, no MuJoCo.
  - `pi_policy.py` holds the network (`NumpyPolicy`), the exact observation builder (`build_obs`) and the
    action -> servo-angle mapping (`targets`).
  - It gives the same actions as stable-baselines3 to 3e-7, and walks the sim robot 146 cm in 10 s with no fall.
    `python pi_policy.py` re-checks this on your computer.
- pyserial for your servo bus, plus whatever library your IMU needs.
- The network is tiny (32 -> 256 -> 256 -> 8): one `act()` takes 0.24 ms on a Pi 4.

## 2. Your hardware

- Raspberry Pi 4B. Hiwonder BusLinker V3 (USB to single-wire half-duplex serial) driving 8 Hiwonder HTD-35H bus
  servos.
- IMU: MPU6050 on I2C (pins 3 and 5), X forward, Y left, Z up.
- 3S LiPo 2200 mAh and 650 mAh packs, a 5 V regulator, a Waveshare LCD face (`face.py` over SPI). Leave your face
  code alone.
- Servo bus IDs 1-8 in the servo order below.
- A stand that holds the robot feet-up, for first tests.

## 3. The contract: your Pi must match the sim exactly

### Servo order (actions and observations both use it)
`FL_hip, FL_knee_servo, FR_hip, FR_knee_servo, RL_hip, RL_knee_servo, RR_hip, RR_knee_servo`
(FL = front left, RR = rear right. Each leg: a hip servo, and a knee servo driving the knee through a crank and push rod.)

### Angles
- Radians, measured **from your standing pose** (0 = standing).
- Positive hip = the leg swings **forward**. Positive knee servo = the knee bends and the **foot lifts**.
  (In the sim's frame, a positive angle turns +x toward +z, hinge axis 0 -1 0, the same for all 8 servos.)
- Your standing pose, the same for every leg (from `joints.json`, side view):
  - thigh (hip axis to knee pin, 96 mm) points down and **30.0 deg behind vertical**: the knee is behind the hip;
  - foot centre straight **below the hip axis** (shin 135 mm, 20.8 deg forward of vertical);
  - knee-servo crank (20 mm) points **backward, 24 deg above horizontal**;
  - hip axles 234 mm above the floor; the body is level.
- HTD-35H position units: 0..1000 over 240 deg, so 1 unit = 0.24 deg = 0.004189 rad.
  `raw[i] = stand_raw[i] + sign[i] * angle_rad[i] / 0.004189`
  - Measure each `stand_raw[i]`: set the joint to the standing pose above and read its position.
  - Measure each `sign[i]` (+1 or -1): step one servo at a time, with your robot on the stand. Your left and right
    servos are mirrored, so their signs will probably be opposite.
  - The servo's own offset command (section 4) can also trim small zero errors.
- Limits (rad from standing): hip -1.187..+1.396, knee servo -1.326..+2.653.
  - `targets()` clamps to these.
  - The policy only reaches +-0.5 rad (+-29 deg), well inside them.
  - Also clamp in raw units on your Pi as a second guard.

### The 50 Hz loop (one action every 20 ms)
```python
import time, numpy as np
from pi_policy import NumpyPolicy, build_obs, targets, CONTROL_DT, GAIT_PERIOD

policy = NumpyPolicy("policies/trot_gentle_6M.npz")
# before walking: ramp to the standing pose, hold it >= 2 s with the robot still,
# average the gyro over that time = gyro_bias, start the tilt filter from the accelerometer
last_action, phase = np.zeros(8), 0.0
angles_prev = read_angles()                      # rad from standing, servo order above
t_next = time.monotonic()
while walking:
    angles = read_angles()
    speeds = (angles - angles_prev) / CONTROL_DT  # rad/s
    angles_prev = angles
    tilt, gyro = imu_update()                    # see "IMU" below
    if -tilt[2] < np.cos(np.radians(40)):        # leaning more than 40 deg = the sim's "fell"
        stop()
    obs = build_obs(tilt, gyro, angles, speeds, last_action, phase)
    action = policy.act(obs)                     # 8 numbers in -1..1
    send_targets(targets(action))                # rad from standing -> raw units -> move command, time 20 ms
    last_action = action
    phase = (phase + CONTROL_DT / GAIT_PERIOD) % 1.0   # + 0.04 per action, 0.5 s stride
    t_next += CONTROL_DT
    time.sleep(max(0.0, t_next - time.monotonic()))
```
The order matters and matches `trot_env.step`. The first observation has `last_action` = zeros and `phase` = 0. Each
later one has the action you just sent and the clock after it moved on.

### Observation (32 numbers; `build_obs` does the scaling)
| slots | what | units / scale |
|---|---|---|
| 0-2 | tilt: which way is down, in your robot's body frame | unit vector, (0, 0, -1) when level |
| 3-5 | gyro | rad/s x 0.25 |
| 6-13 | servo angles | rad from standing |
| 14-21 | servo speeds | rad/s x 0.05 |
| 22-29 | last action | -1..1 |
| 30-31 | gait clock | sin(2 pi phase), cos(2 pi phase) |

### IMU (body frame: x forward, y left, z up; the sim's IMU sits on the deck pad, axes = body axes)
Remap your real chip's axes into this frame, then check every sign:
| your robot does | tilt reads | gyro reads |
|---|---|---|
| level and still | (0, 0, -1) | (0, 0, 0) |
| nose down 10 deg | x = +0.17 | y > 0 while pitching down |
| left side up 10 deg | y = -0.17 | x > 0 while rolling that way |
| turning left (seen from above, counter-clockwise) | - | z > 0 |
- **Tilt:** at rest your accelerometer reads +9.81 on the up axis, so `tilt = -accel / |accel|`.
  - While walking, use a complementary filter (or Mahony/Madgwick) to blend the gyro and accelerometer, and output
    the unit "down" vector.
  - The sim trained with about 0.01 of noise on it.
- **Gyro:** rad/s, minus the bias you average at boot. The sim trained with up to +-0.03 rad/s of leftover bias and
  0.02 of noise.

### Servo speeds
Take the difference between readings, divided by 0.02 s. One position unit per 20 ms is 0.21 rad/s, coarser than the
0.1 rad/s noise the policy trained with. If your speeds look jumpy, try (angle now - angle two steps ago) / 0.04, and
note what you see.

## 4. Your servo bus (Hiwonder bus-servo protocol; check against Hiwonder's protocol PDF)
- **Line:** 115200 baud, 8N1, half duplex. Your BusLinker may echo your own bytes back: check, and drop them if so.
- **Packet:** `0x55 0x55 ID LEN CMD params... CHK`, where LEN = number of params + 3 and
  CHK = ~(ID + LEN + CMD + sum(params)) & 0xFF. Broadcast ID 254 (use it only with one servo connected).
- **Commands used here:**
  - 1 MOVE_TIME_WRITE (pos lo, pos hi, time lo, time hi; use time = 20 ms in the loop);
  - 28 POS_READ (2-byte signed reply), 26 TEMP_READ (deg C), 27 VIN_READ (mV);
  - 13 ID_WRITE, 14 ID_READ;
  - 17/18 ANGLE_OFFSET_ADJUST/WRITE (+-125 units);
  - 24 TEMP_MAX_LIMIT_WRITE (the servo's own shut-off, default 85 C);
  - 31 LOAD_OR_UNLOAD_WRITE (0 = limp).
- **Measure your bus timing first.** On the wire, a move command is about 0.9 ms (7 ms for all 8),
  and a position read is about 1.2 ms plus the servo's reply delay plus USB latency. 8 reads + 8 writes may not
  fit in 20 ms.
  - Time a full read-all + write-all cycle.
  - On Linux, try the serial port's low-latency setting.
  - If it still doesn't fit, write down your measured numbers. You can retrain the sim with your real delay or with
    half-rate angle readings. Don't silently change the loop rate.
  - The sim assumes zero delay between reading the sensors and the servos getting the new target.
  - This build's measurements are in `pi/BUS_TIMING_2026-12-14.md`.

## 5. Heat and safety
- In the sim this policy keeps every one of your servos' motor current under 50 % of stall at least 95.6 % of the time
  (worst servo FR_hip; `python torque_report.py`).
  - RMS load is 22 %; standing is 10-13 %.
  - Older straight policy: 35 % of the time over 50 %. Don't run it on your robot.
- Software stops (defaults you can adjust):
  - any servo at 55 C: warn;
  - 65 C: stop walking and hold the standing pose;
  - tilt over 40 deg: stop;
  - pack voltage under 10.5 V (3.5 V a cell, from VIN_READ): stop.
  - Also consider setting each servo's own TEMP_MAX_LIMIT to about 70 C as a hardware backstop.
- **Ctrl+C:** ramp back to the standing pose over about 1 s and hold. Unloading (limp) drops your robot onto its
  belly, so only do that on the stand or when it's lying down.
- **Powering up:** your servos start wherever they are.
  - Read their positions, then ramp to standing over about 2 s (one move command with time 2000 ms).
  - Do it on the stand, or with the robot lying down and its feet free.

## 6. Your test order
1. Read only: every servo's ID, position, temperature and voltage. No moving.
2. On the stand: step each servo +0.1 rad, one at a time, to find `sign[i]`. Check that the hip swings forward and
   the foot lifts.
3. Set `stand_raw`, ramp to standing, hold. Standing, level and still, the observation should read:
   - tilt about `(0, 0, -1)`;
   - gyro about 0;
   - angles within about 0.02 rad;
   - speeds about 0.
4. Check the IMU sign table above by hand.
5. Run the policy on the stand, feet in the air.
   - Diagonal pairs should move together (FL+RR, then FR+RL half a stride later), 2 strides a second, knees lifting
     in the swing.
   - Check your loop timing and temperatures.
   - The policy never trained feet-up: don't judge walking from this.
6. On the floor, take short walks (5-10 s) with a hand ready.
   - Target 15 cm/s straight ahead.
   - In the sim it drifts left about 12 deg per 30 s because it can't see its heading. A heading controller on your Pi
     is a later step that needs a retrain with a turn command.
7. Log everything (obs, action, raw positions, temperatures, loop time) to a CSV per run, so you can compare it with
   the sim on your training PC.

## 7. Known sim-to-real gaps (measure these on your robot)
- **Servo model:** stiffness (kp 30 N m/rad) and gear inertia (armature 0.005): guesses.
  - A useful test: on the stand, command a +0.3 rad hip step and log position at the fastest read rate.
  - Use that curve to tune your sim's servo model.
- **Delay:** the sim has none between sensors and servos (section 4).
- **Floor:** the feet are 25 mm balls on a flat floor in the sim. Carpet and slopes are untested.
- **Weight:** your robot's mass in the sim is 3.15 kg (6.9 lb). Your real robot is likely lighter (about 4-6 lb), so
  weigh it and update `masses.csv`.

## 8. Other policies in the folder (sim only)
- `trot_straight_part2.zip`: straight one, hard on servos.
- Make `.npz` files with `python pi_policy.py --policy <zip>`.
