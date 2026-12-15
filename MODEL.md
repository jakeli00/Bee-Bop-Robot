# BeeBop's MuJoCo model

`beebop.xml` is the model. `python view.py` opens it with servo sliders.

## Contents
- 17 bodies: body (free joint); per leg a thigh, shin, knee crank and push rod. The rod closes the knee loop.
- 8 position servos: 3.43 N·m stall, 5.8 rad/s top speed. Commands are rad from standing.
- Contact: 25 mm foot spheres, leg capsules, body box. Meshes are visual only.
- Sensors: IMU (orientation, gyro, accel), servo angle/speed/torque, foot sites. Timestep 2 ms.

## Conventions
- Frame: x forward, y left, z up. Feet at z = -211.98 mm standing.
- Units: mm everywhere except `links.json` (kg, m). Mesh scale 0.001.
- Angles: 0 = standing; positive hip swings the leg forward, positive knee bends it.
- Hip +10° with the knee servo held moves the knee -16°.

## Joint limits
- Hip -68° to +80°. Knee servo -76° to +152°, hip-dependent (`joints.json`). Knee -121° to +42°.

## Estimates to replace
- Prints are solid PLA (3.15 kg total). Put real grams in `masses.csv`, rerun `make_xml.py`.
- Servo kp 30 N·m/rad and armature 0.005: tune from a real step test.
- Regulator 20 g, IMU 10 g, wiring 10 g.
- Rear rods: model 53.4 mm, printed 50.7 mm. Negligible.

## Rebuild
`python make_xml.py` after editing `masses.csv`. Needs `parts.json`, `joints.json`, `meshes/`.
