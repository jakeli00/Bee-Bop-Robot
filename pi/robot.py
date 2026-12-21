#!/usr/bin/env python3
"""Run the trained trot policy on your robot (Pi side). See README.md.

  check     servo position, temperature, voltage (read only)
  timing    servo bus timing
  zero      limp, pose legs standing, save: zero [FL FR RL RR]
  sign      find each servo's direction -> calib.json
  stand     ramp to standing, hold, print the observation
  imu       live tilt + gyro
  walk      50 Hz policy loop with safety stops (--seconds 10)
  step      servo step response: step FL_hip 0.3
  limp      servos off: stand or lying down only
  swing     slow swing, 1-2 servos around 500: swing 6 --deg 20
  agent     servo helper for the Mac dashboard (JSON lines)
--sim: MuJoCo instead of hardware (Mac). Logs: logs/.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE)):
    if os.path.exists(os.path.join(_p, "pi_policy.py")):
        sys.path.insert(0, _p)
        break
from pi_policy import NumpyPolicy, build_obs, targets, CONTROL_DT, GAIT_PERIOD, SERVOS   # noqa: E402

IDS = list(range(1, 9))
TICK = math.radians(0.24)
MAX_OFF = 375                    # max units from standing (90 deg)

TEMP_WARN = 55
READS = 2                        # servo position reads per walk step (8 take ~29 ms)
VIN_STOP = 10.5
TILT_STOP = math.radians(40)



def calib_path(sim):
    return os.path.join(HERE, "calib_sim.json" if sim else "calib.json")


def load_calib(sim):
    if os.path.exists(calib_path(sim)):
        with open(calib_path(sim)) as f:
            return json.load(f)
    return {"stand_raw": [500] * 8, "sign": [None] * 8, "stand_measured": False,
            "imu_axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}


def save_calib(c, sim):
    c["saved_at"] = time.strftime("%Y-%m-%d %H:%M")
    with open(calib_path(sim), "w") as f:
        json.dump(c, f, indent=1)
    print("saved", calib_path(sim))


class Map:
    """Servo units <-> rad from standing."""

    def __init__(self, c):
        self.stand = np.array(c["stand_raw"], float)
        self.sign = np.array([s if s in (1, -1) else 1 for s in c["sign"]], float)

    def to_rad(self, raw):
        return self.sign * (np.asarray(raw, float) - self.stand) * TICK

    def to_raw(self, rad):
        raw = np.rint(self.stand + self.sign * np.asarray(rad, float) / TICK)
        return np.clip(np.clip(raw, self.stand - MAX_OFF, self.stand + MAX_OFF), 0, 1000).astype(int)


class Bus:
    """Hiwonder bus-servo protocol over the BusLinker."""

    def __init__(self, port=None, low_latency=True):
        import glob
        import serial
        ports = sorted(glob.glob("/dev/ttyUSB*")) + sorted(glob.glob("/dev/ttyACM*"))
        if not (port or ports):
            sys.exit("no BusLinker found (/dev/ttyUSB*): is its USB plugged into the Pi?")
        self.ser = serial.Serial(port or ports[0], 115200, timeout=0.01)
        self.low_latency = False
        if low_latency:
            self.set_low_latency(True)

    def set_low_latency(self, on):
        try:
            self.ser.set_low_latency_mode(on)
            self.low_latency = on
        except Exception as e:
            if on:
                print(f"(low-latency mode not available: {e})")
            self.low_latency = False

    @staticmethod
    def frame(sid, cmd, params=()):
        body = bytes([sid, len(params) + 3, cmd]) + bytes(params)
        return b"\x55\x55" + body + bytes([(~sum(body)) & 0xFF])

    @staticmethod
    def _find(buf, sid, cmd, ln):
        """Params of the first valid reply frame, or None."""
        i = buf.find(b"\x55\x55")
        while 0 <= i and i + 3 + ln <= len(buf):
            f = buf[i + 2:i + 3 + ln]
            if f[0] == sid and f[1] == ln and f[2] == cmd and (~sum(f[:-1])) & 0xFF == f[-1]:
                return f[3:-1]
            i = buf.find(b"\x55\x55", i + 1)
        return None

    def ask(self, sid, cmd, nparams, timeout=0.015, tries=2):
        req = self.frame(sid, cmd)
        for _ in range(tries):
            self.ser.reset_input_buffer()
            self.ser.write(req)
            buf = self.ser.read(nparams + 6)
            p = self._find(buf, sid, cmd, nparams + 3)
            if p is not None:
                return p
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                buf += self.ser.read(max(1, self.ser.in_waiting))
                p = self._find(buf, sid, cmd, nparams + 3)
                if p is not None:
                    return p
        return None

    def echo_test(self, sid=1):
        """Check whether the BusLinker echoes our bytes."""
        req = self.frame(sid, 28)
        self.ser.reset_input_buffer()
        self.ser.write(req)
        time.sleep(0.03)
        got = self.ser.read(self.ser.in_waiting)
        return got.startswith(req), got

    def move_frame(self, sid, raw, ms):
        raw, ms = int(min(max(raw, 0), 1000)), int(min(max(ms, 0), 30000))
        return self.frame(sid, 1, (raw & 0xFF, raw >> 8, ms & 0xFF, ms >> 8))


class Imu:
    """MPU6050 on I2C bus 1 (0x68): accel in g, gyro in rad/s."""
    ADDR = 0x68

    def __init__(self, bus_no=1):
        try:
            from smbus2 import SMBus
        except ImportError:
            from smbus import SMBus
        self.b = SMBus(bus_no)
        self.b.write_byte_data(self.ADDR, 0x6B, 0)
        self.b.write_byte_data(self.ADDR, 0x1A, 3)
        self.b.write_byte_data(self.ADDR, 0x1B, 0)
        self.b.write_byte_data(self.ADDR, 0x1C, 0)

    def read(self):
        d = bytes(self.b.read_i2c_block_data(self.ADDR, 0x3B, 14))
        v = [int.from_bytes(d[i:i + 2], "big", signed=True) for i in range(0, 14, 2)]
        return np.array(v[0:3]) / 16384.0, np.radians(np.array(v[4:7]) / 131.0)


class RealHW:
    sim = False

    def __init__(self, need_imu, low_latency=True):
        self.bus = Bus(low_latency=low_latency)
        self.imu = None
        if need_imu:
            try:
                self.imu = Imu()
            except Exception as e:
                print(f"IMU not available: {e}")

    now = staticmethod(time.monotonic)

    def sleep_until(self, t):
        dt = t - time.monotonic()
        if dt > 0:
            time.sleep(dt)

    def read_pos(self, sid):
        p = self.bus.ask(sid, 28, 2)
        return None if p is None else int.from_bytes(p, "little", signed=True)

    def read_temp(self, sid):
        p = self.bus.ask(sid, 26, 1)
        return None if p is None else p[0]

    def read_vin(self, sid):
        p = self.bus.ask(sid, 27, 2)
        return None if p is None else int.from_bytes(p, "little")

    def read_load(self, sid):
        p = self.bus.ask(sid, 32, 1)
        return None if p is None else p[0]

    def move(self, sid, raw, ms):
        self.bus.ser.write(self.bus.move_frame(sid, raw, ms))
        self.bus.ser.flush()

    def write_moves(self, raws, ms):
        """Send all 8 moves in one write."""
        self.bus.ser.write(b"".join(self.bus.move_frame(sid, r, ms) for sid, r in zip(IDS, raws)))
        self.bus.ser.flush()

    def set_load(self, sid, on):
        self.bus.ser.write(self.bus.frame(sid, 31, (1 if on else 0,)))
        self.bus.ser.flush()

    def imu_raw(self):
        return self.imu.read()


class TiltFilter:
    """Complementary filter: body-frame down vector + bias-free gyro."""

    def __init__(self, acc_mean, gyro_bias, alpha=0.02):
        self.down = -np.asarray(acc_mean) / np.linalg.norm(acc_mean)
        self.bias = np.asarray(gyro_bias, float)
        self.alpha = alpha

    def update(self, acc, gyr, dt):
        w = gyr - self.bias
        g = self.down + dt * np.cross(self.down, w)
        n = np.linalg.norm(acc)
        if 0.7 < n < 1.3:
            g = (1 - self.alpha) * g + self.alpha * (-acc / n)
        self.down = g / np.linalg.norm(g)
        return self.down.copy(), w


def calibrate_imu(hw, R, seconds=2.0):
    """Average gyro (bias) and accel (filter start) while still."""
    acc, gyr = [], []
    t_end = hw.now() + seconds
    while hw.now() < t_end:
        a, g = hw.imu_raw()
        acc.append(R @ a)
        gyr.append(R @ g)
        hw.sleep_until(hw.now() + 0.01)
    acc, gyr = np.array(acc), np.array(gyr)
    if gyr.std(0).max() > 0.05:
        print("WARNING: the robot moved during the gyro calibration")
    a = acc.mean(0)
    if a[2] < 0.8:
        print(f"WARNING: accelerometer reads {np.round(a, 2)} g in robot axes, not ~(0, 0, +1). "
              "Is the robot level? If it is, the chip is mounted differently: fix imu_axes in calib.json")
    return TiltFilter(a, gyr.mean(0))


def read_all(hw, last=None):
    """Read 8 positions; a failed read keeps the last value."""
    raw, failed = [], []
    for i, sid in enumerate(IDS):
        p = hw.read_pos(sid)
        if p is None:
            failed.append(i)
            p = last[i] if last is not None else None
        raw.append(p)
    return raw, failed


def need(c, stand=True, signs=False):
    if stand and not c.get("stand_measured"):
        sys.exit("standing pose not calibrated yet: run  python3 robot.py zero  first")
    if signs and None in c["sign"]:
        sys.exit("servo directions not set yet: run  python3 robot.py sign  first")


def ramp_to_stand(hw, m, ms=2000, cur=None):
    """Hips to standing first, then knees; ms in total."""
    if cur is None:
        raw = read_all(hw)[0]
        cur = m.to_rad([m.stand[i] if r is None else r for i, r in enumerate(raw)])
    step = np.array(cur, float)
    step[0::2] = 0.0
    hw.write_moves(m.to_raw(step), ms // 2)
    for sid in IDS:
        hw.set_load(sid, True)
    hw.sleep_until(hw.now() + ms / 2000 + 0.1)
    hw.write_moves(m.to_raw(np.zeros(8)), ms // 2)
    hw.sleep_until(hw.now() + ms / 2000 + 0.2)


def log_path(mode, sim):
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    return os.path.join(HERE, "logs", f"{mode}_{time.strftime('%Y%m%d-%H%M%S')}{'_sim' if sim else ''}.csv")


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"log: {path} ({len(rows)} rows)")


def default_policy():
    for p in (os.path.join(HERE, "trot_gentle_6M.npz"),
              os.path.join(os.path.dirname(HERE), "policies", "trot_gentle_6M.npz")):
        if os.path.exists(p):
            return p
    sys.exit("trot_gentle_6M.npz not found")


def stats(ms):
    ms = np.asarray(ms)
    return f"{ms.mean():6.2f} {np.percentile(ms, 95):6.2f} {ms.max():6.2f}"


def mode_check(hw, c, a):
    m = Map(c)
    print(f"{'ID':>3} {'servo':<15}{'pos':>6}{'deg from stand':>16}{'temp C':>8}{'volts':>7}")
    for i, sid in enumerate(IDS):
        p, t, v = hw.read_pos(sid), hw.read_temp(sid), hw.read_vin(sid)
        ang = f"{math.degrees(m.sign[i] * (p - m.stand[i]) * TICK):+.1f}" if p is not None else "-"
        print(f"{sid:>3} {SERVOS[i]:<15}{p if p is not None else 'NO ANSWER':>6}{ang:>16}"
              f"{t if t is not None else '-':>8}{(v / 1000 if v else 0):>7.2f}")
    print("calibration:", "standing pose measured" if c.get("stand_measured") else "standing pose NOT measured",
          "| signs", c["sign"])


def mode_timing(hw, c, a, n=100):
    policy = NumpyPolicy(a.policy or default_policy())
    if not hw.sim:
        echo, got = hw.bus.echo_test()
        print(f"BusLinker echoes our own bytes: {'yes' if echo else 'no'}  (reply bytes: {got.hex(' ')})")
    raw0, failed = read_all(hw)
    if failed:
        sys.exit(f"no answer from {[SERVOS[i] for i in failed]}")
    settings = [True, False] if (not hw.sim) else [None]
    for ll in settings:
        if ll is not None:
            hw.bus.set_low_latency(ll)
            print(f"\nlow-latency mode {'ON' if hw.bus.low_latency else 'OFF'}")
        T = {k: [] for k in ("read 8", "imu", "policy", "write 8", "total")}
        fails = 0
        for _ in range(n):
            t0 = hw.now()
            _, f = read_all(hw, raw0)
            t1 = hw.now()
            if getattr(hw, "imu", None) is not None or hw.sim:
                hw.imu_raw()
            t2 = hw.now()
            policy.act(np.zeros(32, np.float32))
            t3 = hw.now()
            hw.write_moves(raw0, 20)
            t4 = hw.now()
            fails += len(f)
            for k, d in zip(T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                T[k].append(d * 1000)
        print(f"{'ms':<10}{'mean':>7}{'p95':>7}{'max':>7}   ({n} cycles, {fails} failed reads)")
        for k, v in T.items():
            print(f"{k:<10}{stats(v)}")
        p95 = np.percentile(T["total"], 95)
        print(f"-> sense-to-send cycle p95 {p95:.1f} ms: {'FITS' if p95 < CONTROL_DT * 1000 else 'DOES NOT FIT'} "
              f"in the {CONTROL_DT * 1000:.0f} ms loop (temps/voltage are read in the slack after the send)")


def mode_zero(hw, c, a):
    """Limp the chosen legs, you pose them standing, save their zero."""
    legs = [x.upper() for x in a.args] or ["FL", "FR", "RL", "RR"]
    if any(l not in ("FL", "FR", "RL", "RR") for l in legs):
        sys.exit("usage: python3 robot.py zero [FL FR RL RR]")
    idx = [i for i, n in enumerate(SERVOS) if n[:2] in legs]
    for i in idx:
        hw.set_load(IDS[i], False)
    print(f"{' '.join(legs)} limp. Pose each leg standing: thigh 30 deg behind vertical, foot under the hip.")
    if sys.stdin.isatty():
        input("Press Enter when the legs are in place ")
    else:
        for left in range(int(a.seconds), 0, -5):
            print(f"  reading in {left} s", flush=True)
            hw.sleep_until(hw.now() + min(5, left))
    raw = [hw.read_pos(IDS[i]) for i in idx]
    if None in raw:
        sys.exit(f"no answer from {[SERVOS[i] for i, r in zip(idx, raw) if r is None]}, nothing saved")
    old = list(c["stand_raw"])
    for i, r in zip(idx, raw):
        c["stand_raw"][i] = int(r)
        hw.set_load(IDS[i], True)
        hw.move(IDS[i], int(r), 300)
    c["stand_measured"] = True
    save_calib(c, hw.sim)
    for i, r in zip(idx, raw):
        print(f"  {SERVOS[i]:<15} zero {old[i]} -> {r} ({(r - old[i]) * 0.24:+.1f} deg)")
    if any(abs(r - old[i]) * 0.24 > 20 for i, r in zip(idx, raw)):
        print("WARNING: a zero moved over 20 deg. Was that leg held in the standing pose?")


def mode_sign(hw, c, a):
    need(c)
    m = Map(c)
    print("Robot on the stand, feet free. Each servo steps +0.1 rad (24 units) and back. Answer y / n "
          "(r = repeat, s = skip).")
    ramp_to_stand(hw, m)
    q = {0: "did the leg swing FORWARD (foot toward the face)?", 1: "did the knee bend so the foot LIFTED?"}
    for i, sid in enumerate(IDS):
        base = int(m.stand[i])
        while True:
            hw.move(sid, base + 24, 400)
            hw.sleep_until(hw.now() + 0.8)
            ans = input(f"{SERVOS[i]:<15} {q[i % 2]} [y/n/r/s] ").strip().lower()
            hw.move(sid, base, 400)
            hw.sleep_until(hw.now() + 0.6)
            if ans in ("y", "n", "s"):
                break
        if ans != "s":
            c["sign"][i] = 1 if ans == "y" else -1
    save_calib(c, hw.sim)
    print("signs:", c["sign"], "(left and right are mirrored, so expect them to differ)")


def mode_stand(hw, c, a):
    need(c)
    m = Map(c)
    ramp_to_stand(hw, m)
    R = np.array(c["imu_axes"], float)
    f = calibrate_imu(hw, R) if (hw.sim or hw.imu is not None) else None
    print("holding the standing pose (Ctrl+C to quit; the servos keep holding). Expect tilt ~(0, 0, -1), "
          "gyro ~0, angles within ~1 deg, speeds ~0.")
    prev, tp = m.to_rad(read_all(hw)[0]), hw.now()
    t_end = hw.now() + (a.seconds if hw.sim else 1e9)
    try:
        while hw.now() < t_end:
            raw, failed = read_all(hw)
            t = hw.now()
            ang = m.to_rad([r if r is not None else m.stand[i] for i, r in enumerate(raw)])
            spd, prev, dt, tp = (ang - prev) / max(t - tp, 1e-3), ang, t - tp, t
            line = f"angles deg {np.round(np.degrees(ang), 1)}  speeds {np.round(spd, 2)}"
            if f is not None:
                acc, gyr = hw.imu_raw()
                down, w = f.update(R @ acc, R @ gyr, dt)
                line += f"  tilt {np.round(down, 3)}  gyro {np.round(w, 3)}"
            if failed:
                line += f"  NO ANSWER {[SERVOS[i] for i in failed]}"
            print(line)
            hw.sleep_until(t + 0.2)
    except KeyboardInterrupt:
        print("\nstopped; servos holding the standing pose")


def mode_imu(hw, c, a):
    if not hw.sim and hw.imu is None:
        sys.exit("no IMU")
    R = np.array(c["imu_axes"], float)
    print("keep the robot still for 2 s ...")
    f = calibrate_imu(hw, R)
    print(f"gyro bias {np.round(f.bias, 3)} rad/s (body x, y, z) - removed from now on.\n"
          "Check: level -> tilt (0, 0, -1); nose down 10 deg -> tilt x +0.17, gyro y > 0 while "
          "pitching;\nleft side up 10 deg -> tilt y -0.17, gyro x > 0 while rolling; turn left -> gyro z > 0. "
          "Ctrl+C to quit.")
    tp, t_print = hw.now(), 0.0
    t_end = hw.now() + (a.seconds if hw.sim else 1e9)
    try:
        while hw.now() < t_end:
            acc, gyr = hw.imu_raw()
            t = hw.now()
            down, w = f.update(R @ acc, R @ gyr, t - tp)
            tp = t
            if t >= t_print:
                t_print = t + 0.1
                print(f"tilt {down[0]:+.3f} {down[1]:+.3f} {down[2]:+.3f}   gyro {w[0]:+.2f} {w[1]:+.2f} {w[2]:+.2f} rad/s"
                      f"   nose down {math.degrees(math.asin(np.clip(down[0], -1, 1))):+5.1f} deg"
                      f"   left side up {math.degrees(math.asin(np.clip(-down[1], -1, 1))):+5.1f} deg")
            hw.sleep_until(t + 0.01)
    except KeyboardInterrupt:
        pass


def mode_step(hw, c, a):
    need(c)
    if len(a.args) != 2 or a.args[0] not in SERVOS:
        sys.exit(f"usage: python3 robot.py step <servo> <rad>   servo one of {SERVOS}")
    i, rad = SERVOS.index(a.args[0]), float(a.args[1])
    if c["sign"][i] is None:
        sys.exit(f"{SERVOS[i]}'s direction is not set: run  python3 robot.py sign  first")
    if abs(rad) > 0.5:
        sys.exit("keep the step within +-0.5 rad")
    m, sid = Map(c), IDS[i]
    ramp_to_stand(hw, m)
    goal = int(m.to_raw(np.eye(8)[i] * rad)[i])
    rows, t0, sent = [], hw.now(), False
    while hw.now() - t0 < 1.5:
        t = hw.now() - t0
        if not sent and t >= 0.25:
            hw.move(sid, goal, a.ms)
            sent = True
        p = hw.read_pos(sid)
        rows.append([round(t, 5), rad if sent else 0.0, p, None if p is None else m.sign[i] * (p - m.stand[i]) * TICK])
        if hw.sim:
            hw.sleep_until(hw.now() + 0.002)
    ramp_to_stand(hw, m, 1000)
    write_csv(log_path(f"step_{SERVOS[i]}", hw.sim), ["t_s", "cmd_rad", "pos_raw", "angle_rad"], rows)
    ang = np.array([r[3] if r[3] is not None else np.nan for r in rows], float)
    tt = np.array([r[0] for r in rows])
    after = tt >= 0.25
    reach = lambda frac: tt[after][np.argmax(ang[after] * np.sign(rad) >= frac * abs(rad))] - 0.25
    print(f"{len(rows)} reads in 1.5 s ({len(rows) / 1.5:.0f} Hz); 10-90% rise {1000 * (reach(0.9) - reach(0.1)):.0f} ms, "
          f"peak {np.nanmax(ang * np.sign(rad)):.3f} rad, final {ang[-1]:.3f} rad (command {rad})")


def mode_limp(hw, c, a):
    if not hw.sim and input("servos go limp and the robot drops: is it on the stand or lying down? type yes: ") != "yes":
        sys.exit("cancelled")
    for sid in IDS:
        hw.set_load(sid, False)
    print("all servos off")


def mode_walk(hw, c, a):
    need(c, signs=True)
    m, R = Map(c), np.array(c["imu_axes"], float)
    if not hw.sim and hw.imu is None:
        sys.exit("no IMU: the policy needs tilt and gyro")
    policy = NumpyPolicy(a.policy or default_policy())

    temps = [hw.read_temp(sid) for sid in IDS]
    vin = hw.read_vin(1)
    if None in temps or vin is None:
        sys.exit(f"no answer from {[SERVOS[i] for i, t in enumerate(temps) if t is None] or 'servo 1 (voltage)'}")
    if vin / 1000 < VIN_STOP + 0.3:
        sys.exit(f"battery {vin / 1000:.2f} V: charge it first")
    print(f"pre-flight ok: temps {temps} C, battery {vin / 1000:.2f} V")

    ramp_to_stand(hw, m)
    print("standing; hold still 2 s for the gyro calibration ...")
    filt = calibrate_imu(hw, R)
    print(f"gyro bias {np.round(filt.bias, 3)} rad/s. Walking for {a.seconds:g} s (Ctrl+C = stop and stand)")

    rows, event = [], "done"
    last_action, phase = np.zeros(8), 0.0
    raw, failed = read_all(hw)
    if failed:
        sys.exit(f"no answer from {[SERVOS[i] for i in failed]}")
    angles, speeds = m.to_rad(raw), np.zeros(8)
    t_read = np.full(8, hw.now())
    fail_run = np.zeros(8, int)
    warned, overruns, hk = False, 0, 0
    start = t_next = t_prev = hw.now()
    x0 = hw.base_xy() if hw.sim else None
    try:
        for step in range(int(round(a.seconds / CONTROL_DT))):
            t0 = hw.now()
            failed = []
            for i in ((READS * step + j) % 8 for j in range(READS)):
                p = hw.read_pos(IDS[i])
                if p is None:
                    failed.append(i)
                    fail_run[i] += 1
                    continue
                fail_run[i], raw[i] = 0, p
                new = m.sign[i] * (p - m.stand[i]) * TICK
                speeds[i] = (new - angles[i]) / max(t0 - t_read[i], 0.005)
                angles[i], t_read[i] = new, t0
            if fail_run.max() >= 3:
                event = f"stop: {SERVOS[int(fail_run.argmax())]} not answering"
                break
            dt = min(max(t0 - t_prev, 0.005), 0.1) if step else CONTROL_DT
            t_prev = t0
            acc, gyr = hw.imu_raw()
            tilt, gyro = filt.update(R @ acc, R @ gyr, dt)
            if -tilt[2] < math.cos(TILT_STOP):
                event = "stop: tilted over 40 deg"
                break
            obs = build_obs(tilt, gyro, angles, speeds, last_action, phase)
            action = policy.act(obs)
            tgt = targets(action)
            raw_t = m.to_raw(tgt)
            hw.write_moves(raw_t, a.move_ms)
            t_sent = hw.now()
            last_action = action
            phase = (phase + CONTROL_DT / GAIT_PERIOD) % 1.0

            t_next += CONTROL_DT
            ev = ""
            if hw.sim or t_next - hw.now() > 0.004:
                if step % 50 == 49:
                    v = hw.read_vin(IDS[hk % 8])
                    vin = v if v is not None else vin
                else:
                    k = hk % 8
                    tv = hw.read_temp(IDS[k])
                    temps[k] = tv if tv is not None else temps[k]
                    hk += 1
            if vin / 1000 < VIN_STOP:
                event = f"stop: battery {vin / 1000:.2f} V"
            elif max(temps) >= TEMP_WARN and not warned:
                warned, ev = True, f"warn: {SERVOS[int(np.argmax(temps))]} at {max(temps)} C"
                print(ev)
            rows.append([round(t0 - start, 4), round((t_sent - t0) * 1000, 2), round(phase, 3)]
                        + [round(float(x), 5) for x in obs] + [round(float(x), 4) for x in action]
                        + list(raw_t) + list(raw) + list(temps) + [vin]
                        + [round(float(x), 4) for x in np.concatenate([acc, gyr])]
                        + [len(failed), event if event != "done" else ev])
            if event != "done":
                break
            if hw.now() > t_next:
                overruns += 1
                if hw.now() > t_next + CONTROL_DT:
                    t_next = hw.now()
            hw.sleep_until(t_next)
    except KeyboardInterrupt:
        event = "stop: Ctrl+C"
    finally:
        hw.write_moves(m.to_raw(np.zeros(8)), 1000)
        hw.sleep_until(hw.now() + 1.2)
        header = (["t_s", "sense_to_send_ms", "phase_next"] + [f"obs{i}" for i in range(32)]
                  + [f"act_{s}" for s in SERVOS] + [f"cmd_raw_{s}" for s in SERVOS] + [f"pos_raw_{s}" for s in SERVOS]
                  + [f"temp_{s}" for s in SERVOS] + ["vin_mv", "acc_x_g", "acc_y_g", "acc_z_g", "gyr_x", "gyr_y", "gyr_z",
                                                     "failed_reads", "event"])
        write_csv(log_path("walk", hw.sim), header, rows)
        if rows:
            lat = [r[1] for r in rows]
            print(f"{event} after {len(rows) * CONTROL_DT:.1f} s | sense-to-send ms mean/p95/max {stats(lat)} | "
                  f"{overruns} overruns of 20 ms | failed reads {sum(r[-2] for r in rows)} | "
                  f"max temp {max(temps)} C | battery {vin / 1000:.2f} V")
        if hw.sim and x0 is not None:
            x, y, head = hw.base_xy()
            print(f"sim: walked {100 * (x - x0[0]):.1f} cm forward, {100 * (y - x0[1]):.1f} cm sideways, "
                  f"heading {head - x0[2]:+.1f} deg")


def mode_swing(hw, c, a):
    """Swing one or two servos slowly around standing."""
    need(c, signs=True)
    ids = [int(x) for x in a.args][:2]
    if not ids:
        sys.exit("usage: python3 robot.py swing <id> [<id>] [--deg 11.5] [--period 3] [--cycles 3]")
    m, half = Map(c), a.period / 2
    ramp_to_stand(hw, m, 1000)
    rows, t0 = [], hw.now()

    def go(group, deg, ms):
        rad = np.zeros(8)
        rad[[s - 1 for s in group]] = math.radians(deg)
        raw = m.to_raw(rad)
        hw.write_moves(raw, ms)
        return raw

    def watch(sec, label):
        t_end = hw.now() + sec
        while hw.now() < t_end:
            rows.append([round(hw.now() - t0, 3), label] + [hw.read_pos(s) for s in ids])
            hw.sleep_until(hw.now() + 0.02)

    cmd = {s: [] for s in ids}
    try:
        for group in [[s] for s in ids] + ([ids] if len(ids) == 2 else []):
            print(f"IDs {group}: {a.cycles} swings of +-{a.deg:.1f} deg")
            for _ in range(a.cycles):
                for sgn in (1, -1):
                    raw = go(group, sgn * a.deg, int(half * 1000))
                    for s in group:
                        cmd[s].append(int(raw[s - 1]))
                    watch(half, f"{group} {'+' if sgn > 0 else '-'}")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        ramp_to_stand(hw, m, 1000)
        write_csv(log_path("swing", hw.sim), ["t_s", "phase"] + [f"pos_{s}" for s in ids], rows)
        for k, sid in enumerate(ids):
            got = [r[2 + k] for r in rows if r[2 + k] is not None]
            print(f"ID {sid}: reached {min(got)}-{max(got)}, commanded {min(cmd[sid])}-{max(cmd[sid])}")


def mode_agent(hw, c, a):
    """Dashboard helper: state, angle, stand, torque, set_zero."""
    m, temps, torque, k, tgt = Map(c), [None] * 8, [None] * 8, 0, None
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        try:
            op = msg.get("op")
            if op == "set_zero":
                raw = [hw.read_pos(s) for s in IDS]
                if None in raw:
                    raise RuntimeError("a servo did not answer, nothing saved")
                old = list(c["stand_raw"])
                c["stand_raw"], c["stand_measured"] = [int(r) for r in raw], True
                save_calib(c, hw.sim)
                m, tgt = Map(c), np.zeros(8)
                for s, r in zip(IDS, raw):
                    hw.move(s, int(r), 200)
                res = {"ok": True, "targets": [0.0] * 8, "calib": c,
                       "changes": [round((r - o) * 0.24, 1) for r, o in zip(raw, old)]}
            elif op == "torque" and msg.get("on"):
                raw = [hw.read_pos(s) for s in IDS]
                if None in raw:
                    raise RuntimeError("a servo did not answer, torque left as is")
                tgt = m.to_rad(raw)
                for s, r in zip(IDS, raw):
                    hw.move(s, int(r), 300)
                    hw.set_load(s, True)
                torque = [1] * 8
                res = {"ok": True, "targets": [round(math.degrees(x), 1) for x in tgt]}
            elif op == "torque":
                for s in IDS:
                    hw.set_load(s, False)
                tgt, torque = None, [0] * 8
                res = {"ok": True}
            elif op == "stand":
                ramp_to_stand(hw, m, 2000, cur=tgt)
                tgt, torque = np.zeros(8), [1] * 8
                res = {"ok": True, "targets": [0.0] * 8}
            elif op == "angle":
                if tgt is None:
                    tgt = m.to_rad([hw.read_pos(s) for s in IDS])
                tgt[int(msg["i"])] = math.radians(float(msg["deg"]))
                for s in IDS:
                    hw.set_load(s, True)
                torque = [1] * 8
                hw.write_moves(m.to_raw(tgt), 150)
                res = {"ok": True, "targets": [round(math.degrees(x), 1) for x in tgt]}
            else:
                temps[k % 8] = hw.read_temp(IDS[k % 8])
                if hasattr(hw, "read_load"):
                    torque[k % 8] = hw.read_load(IDS[k % 8])
                k += 1
                raw = [hw.read_pos(s) for s in IDS]
                deg = [None if r is None else round(math.degrees(m.sign[i] * (r - m.stand[i]) * TICK), 1)
                       for i, r in enumerate(raw)]
                res = {"ok": True, "raw": raw, "deg": deg, "temps": temps, "torque": torque, "vin": hw.read_vin(1),
                       "calibrated": bool(c.get("stand_measured")) and None not in c["sign"]}
        except Exception as e:
            res = {"ok": False, "err": f"{type(e).__name__}: {e}"}
        a.out.write(json.dumps(res) + "\n")
        a.out.flush()


MODES = {"check": mode_check, "timing": mode_timing, "zero": mode_zero, "sign": mode_sign, "stand": mode_stand,
         "imu": mode_imu, "walk": mode_walk, "step": mode_step, "limp": mode_limp, "swing": mode_swing,
         "agent": mode_agent}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=list(MODES))
    p.add_argument("args", nargs="*")
    p.add_argument("--seconds", type=float, default=10, help="walk length (and stand/imu length in --sim)")
    p.add_argument("--policy", default=None, help="policy .npz (default trot_gentle_6M.npz)")
    p.add_argument("--ms", type=int, default=20, help="move time for the step test")
    p.add_argument("--move-ms", type=int, default=20, help="move time sent with each walk command")
    p.add_argument("--no-low-latency", action="store_true")
    p.add_argument("--sim", action="store_true", help="Mac only: MuJoCo instead of the real servos and IMU")
    p.add_argument("--deg", type=float, default=11.5, help="swing size each way")
    p.add_argument("--period", type=float, default=3.0, help="seconds per swing")
    p.add_argument("--cycles", type=int, default=3)
    a = p.parse_args()
    if a.mode == "agent":
        a.out, sys.stdout = sys.stdout, sys.stderr
    c = load_calib(a.sim)
    if a.sim:
        from sim_hw import SimHW
        hw = SimHW(os.path.dirname(HERE), imu_axes=c["imu_axes"])
        if not os.path.exists(calib_path(True)):
            c = hw.true_calib()
    else:
        hw = RealHW(need_imu=a.mode in ("imu", "stand", "walk", "timing"), low_latency=not a.no_low_latency)
    MODES[a.mode](hw, c, a)


if __name__ == "__main__":
    main()
