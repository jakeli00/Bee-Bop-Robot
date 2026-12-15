"""Mac only: MuJoCo stand-in for the servo bus and IMU (robot.py --sim)."""
import os
import numpy as np
import mujoco

TICK = np.radians(0.24)
TRUE_STAND = np.array([506, 493, 497, 511, 488, 502, 515, 495], float)
TRUE_SIGN = np.array([1, 1, -1, -1, 1, 1, -1, -1], float)
GYRO_BIAS_DPS = np.array([-6.5, 0.8, -0.4])


class SimHW:
    sim = True

    def __init__(self, model_dir, imu_axes=None, seed=0):
        self.m = mujoco.MjModel.from_xml_path(os.path.join(model_dir, "beebop.xml"))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetData(self.m, self.d)
        self.qadr = [self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]] for i in range(8)]
        self.kp = self.m.actuator_gainprm[:, 0].copy()
        self.lo, self.hi = self.m.actuator_ctrlrange[:, 0].copy(), self.m.actuator_ctrlrange[:, 1].copy()
        self.R = np.eye(3) if imu_axes is None else np.asarray(imu_axes, float)
        self.traj = [(0.0, 0.0, 0.0, 0.0)] * 8
        self.rng = np.random.default_rng(seed)
        self.base = self.m.body("base").id
        self.sleep_until(0.3)

    def true_calib(self):
        return {"stand_raw": TRUE_STAND.astype(int).tolist(), "sign": TRUE_SIGN.astype(int).tolist(),
                "stand_measured": True, "imu_axes": self.R.astype(int).tolist()}

    def now(self):
        return self.d.time

    def sleep_until(self, t):
        while self.d.time < t - 1e-9:
            for i in range(8):
                t0, a, b, dur = self.traj[i]
                s = 1.0 if dur <= 0 else min(1.0, (self.d.time - t0) / dur)
                self.d.ctrl[i] = a + (b - a) * s
            mujoco.mj_step(self.m, self.d)

    def read_pos(self, sid):
        i = sid - 1
        return int(round(TRUE_STAND[i] + TRUE_SIGN[i] * self.d.qpos[self.qadr[i]] / TICK))

    def read_temp(self, sid):
        return 38

    def read_vin(self, sid):
        return 11800

    def move(self, sid, raw, ms):
        i = sid - 1
        raw = min(max(int(raw), 0), 1000)
        goal = np.clip(TRUE_SIGN[i] * (raw - TRUE_STAND[i]) * TICK, self.lo[i], self.hi[i])
        self.set_load(sid, True)
        self.traj[i] = (self.d.time, float(self.d.ctrl[i]), float(goal), ms / 1000.0)

    def write_moves(self, raws, ms):
        for sid, r in zip(range(1, 9), raws):
            self.move(sid, r, ms)

    def set_load(self, sid, on):
        i = sid - 1
        k = self.kp[i] if on else 0.0
        self.m.actuator_gainprm[i, 0], self.m.actuator_biasprm[i, 1] = k, -k

    def imu_raw(self):
        acc = self.R.T @ (self.d.sensor("imu_acc").data / 9.81) + self.rng.normal(0, 0.004, 3)
        gyr = np.degrees(self.R.T @ self.d.sensor("imu_gyro").data) + GYRO_BIAS_DPS + self.rng.normal(0, 0.05, 3)
        return np.round(acc * 16384) / 16384, np.radians(np.round(gyr * 131) / 131)

    def base_xy(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        return self.d.qpos[0], self.d.qpos[1], np.degrees(np.arctan2(R[1, 0], R[0, 0]))
