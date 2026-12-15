# BeeBop's MuJoCo model (as printed)

**`beebop.xml` is your robot's model.** Open it with `python view.py` (needs `pip install mujoco`). In the
viewer's right panel, the Control sliders move your 8 servos.

## What the model contains

- **Moving pieces (17 bodies):** your robot's body has a free joint. Each leg has:
  - a thigh on the hip servo;
  - a shin on a free knee pin;
  - a knee crank on the knee servo;
  - a push rod.

  The rod's lower ball end ties to the shin lever pin. That closes the loop and drives the knee exactly as on your real
  robot.
- **8 motors = your 8 HTD-35H servos:** position control. Torque clips at 3.43 N m stall; damping sets top speed
  5.8 rad/s (0.18 s / 60 deg). Each servo's command is its angle in
  radians from your standing pose.
- **Contact:** a 25 mm sphere per foot (your neoprene band), capsules on the thighs and shins, and a box for the
  body. Your robot only touches the floor. The STL meshes are only for looks.
- **Sensors:** your IMU on the deck pad (orientation, gyro, accelerometer), plus the angle, speed and torque of every
  servo. There are also foot sites.
- **Timestep** 2 ms. The sim runs about 34x real time on one core.

## Checks it passed (run with `check_model.py` from the CAD export scripts)

- The push-rod loop closes at standing (0.0000 mm gap).
- Over 10 hip and knee-servo poses, the shin, rod and foot positions match your CAD leg linkage (`legs.py`) to
  0.001 mm.
- Servos driving the hanging legs reach the CAD foot positions exactly without gravity.
  - With gravity your feet sag 0.2-0.9 mm, and up to 12 mm at the most bent poses.
  - That's the servo's position stiffness (see the kp note below).
- Dropped on the floor holding your standing pose, your robot stands on all four feet with no tilt.
  - It sinks about 2 mm under its weight (servo give plus foot contact).
  - Each servo uses 10-13 % of its stall torque.

## Which robot this is

This is the robot you built:
- the **Nov 10 front body** you printed: chassis, flat lid, 2 hollow shoulder caps;
- the **shortened-waist rear**: chassis, and a lid with the shoulder drums built in;
- your current legs and hip brackets;
- the 4 servo support rods;
- the electronics rack with both packs, the regulator, the Pi, the BusLinker and the IMU.

Everything is in your CAD standing pose.

## Files

| File | What it is |
|---|---|
| `meshes/` | 32 STL files, one per part, in mm, each in its own part frame. The Nov 10 front parts end in `_nov10`. |
| `parts.json` | All 72 of your parts: which mesh, which moving piece (link) it belongs to, and its position and rotation in the standing pose. Also the ground height. |
| `beebop.xml` | Your MuJoCo model. Generated: don't edit by hand. |
| `make_xml.py` | Rebuilds `beebop.xml` (and `links.json`). **Run `python make_xml.py` after you edit `masses.csv`.** The servo and contact settings are at the top of the file. |
| `view.py` | Opens your model in MuJoCo's viewer. |
| `beebop_mujoco.png` | A picture of your model standing. |
| `masses.csv` | Grams per part and where each number came from. **Edit this** with your slicer grams or scale readings, then run `make_xml.py`. |
| `links.py` | Works out each link's mass, center of mass and inertia from `parts.json` + `masses.csv` + the meshes. `make_xml.py` runs it for you. |
| `links.json` | 17 links: `body`, plus `thigh`, `shin`, `crank` and `rod` for each leg (FL, FR, RL, RR). Mass in kg, center of mass in m, inertia in kg m^2 (MuJoCo `fullinertia` order). |
| `joints.json` | For each leg (all in mm): hip axis, knee pin, knee-servo axis, crank pin, shin lever pin and foot center. Also link lengths, foot radius, joint limits and the HTD-35H servo data. |
| `pose_map.json` | Your full CAD clearance grid: hip angle x knee-servo angle in 4 deg steps. The `FL` block covers parts inside one leg and the `RL` block covers the leg against the body. A pose is safe only if both are >= 1 mm. |

## Conventions

- **Robot frame:** x forward, y left, z up, with the origin at your CAD robot origin. In the standing pose your feet
  touch the ground at z = -211.98 mm.
- **Units:** everything is in mm except `links.json`. MuJoCo works in meters: use mesh `scale="0.001 0.001 0.001"`
  and divide positions by 1000.
- **Rotations:** `p_robot = rot @ p_part + pos_mm`. `quat_wxyz` is the same rotation, in MuJoCo's order.
- **Joint angles:** 0 is your standing pose. A positive angle turns +x toward +z (hinge axis `0 -1 0`).
  - Hip: positive swings the whole leg forward if the knee angle is held.
  - Knee: positive bends it.
  - Because of the push rod, turning the hip with the knee servo held still also changes the knee angle
    (hip +10 deg -> knee -16 deg). Near standing, the knee follows the knee servo almost 1:1.
- **Each leg is a closed loop:** body -> hip -> thigh -> knee -> shin, and body -> knee servo -> crank -> crank pin
  -> push rod. The rod's lower ball end joins the shin lever pin (in MuJoCo, an equality `connect`).
- **Both servos of each leg ride on the body.** Your legs carry only printed parts, the push rod, bearings and the
  foot band.

## Your joint limits (all four legs, from the CAD clearance check)

- Hip: -68 to +80 deg.
- Knee servo: -76 deg up to the end of the CAD sweep (+152). The safe knee-servo window depends on the hip angle:
  see `knee_servo_range_per_hip_deg` in `joints.json`.
- Knee (shin relative to thigh): -121 to +42 deg. At +42 the shin is 1 mm from the thigh.

## Your servos (HTD-35H, online listings)

64 g, 35 kg-cm stall torque (3.43 N m) at 11.1 V, 0.18 s per 60 deg (5.8 rad/s), 240 deg range, 9-12.6 V.

## Assumptions to check on your robot

- **Printed part weights: solid PLA**, an upper limit.
  - Your real prints are lighter, so the model (3.15 kg) is heavier than your robot for now.
  - Put your slicer's grams into `masses.csv` and rerun `python make_xml.py`.
  - Weigh your whole robot once to check the total in `links.json`.
- **Servo stiffness (kp 30 N m/rad) and gearing (armature 0.005 kg m^2) are estimates.**
  - Tune them once you can test a real servo, for example by timing a big step command and pushing on a held leg.
  - They're also good candidates to randomize during PPO training.
- **Joint limits:** the limits in the model are each joint's own range. Your hip and knee-servo limits also depend on
  each other (`joints.json` → `knee_servo_range_per_hip_deg`), and your training environment should enforce that.
- **Hip brackets and plugs: included.** Not using them? Set their grams to 0.
- **Shins: current version** (knee insert holes), about 10 g heavier than Nov 10, same motion geometry.
- **The rear is the shortened-waist version:** back corners at |y| 69.5 mm instead of 88.9, rear legs 19.4 mm further
  in. Its lid has the shoulder drums built in, so there are no separate rear caps.
- **The 4 servo support rods are body parts, solid PLA:**
  - `lf_rod_front` (92.2 mm, 12.1 g) at the front hips and front knees;
  - `lf_rod_rear` (53.4 mm, 6.7 g) at the rear hips and rear knees. Your printed rear rods are now 50.7 mm; the model
    still uses 53.4 mm. No meaningful difference.
- **Estimated masses:** your regulator model is unknown, so it uses an estimate (20 g). IMU 10 g and wiring 10 g are
  estimates too. Wiring sits lumped at (40, 0, -10) mm.
- **Still to set on your real robot:** each servo's bus ID, zero offset and turning direction.

## Regenerating

Your CAD export scripts (`export.py`, `check_model.py`, `legs.py`; not in this repo yet) rebuild everything here from
your CAD snapshot, including `beebop.xml`. They keep your edits to `masses.csv` and don't touch this file. Run
`python check_model.py render` to redo the checks and the picture.
