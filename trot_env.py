"""Trot training environment (MuJoCo + gymnasium).

  python trot_env.py [step]      run the tests
"""
import os
import sys
import time
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
LEGS = ["FL", "FR", "RL", "RR"]
HIPS = [0, 2, 4, 6]
KNEES = [1, 3, 5, 7]


class TrotEnv(gym.Env):
    """One simulated robot: reset(), then step(action) every 20 ms."""

    CONTROL_DT = 0.02
    ACTION_SCALE = 0.5

    GAIT_PERIOD = 0.5
    LEG_OFFSET = np.array([0.0, 0.5, 0.5, 0.0])

    GYRO_SCALE = 0.25
    SPEED_SCALE = 0.05

    TARGET_SPEED = 0.15
    STAND_HEIGHT = 0.210
    WEIGHTS = {
        "speed":   1.0,
        "gait":    0.5,
        "upright": -5.0,
        "height":  -0.1,
        "drift":   -0.2,
        "heading": -0.3,
        "smooth":  -0.01,
        "effort":  -0.5,
        "overload": -0.1,
    }

    TORQUE_LIMIT = 0.45
    TORQUE_SOFT = 0.1

    MAX_STEPS = 500
    MIN_HEIGHT = 0.14
    MAX_TILT_DEG = 40
    FALL_PENALTY = -10.0

    GYRO_BIAS = 0.03
    GYRO_NOISE = 0.02
    TILT_NOISE = 0.01
    ANGLE_NOISE = 0.005
    SPEED_NOISE = 0.1

    def __init__(self, noise=True):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(os.path.join(HERE, "beebop.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.n_substeps = round(self.CONTROL_DT / m.opt.timestep)
        self.stand = np.zeros(m.nu)
        self.low = m.actuator_ctrlrange[:, 0]
        self.high = m.actuator_ctrlrange[:, 1]
        self.servo_qpos = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]

        self.floor = m.geom("floor").id
        self.feet = [m.geom(f"{leg}_foot").id for leg in LEGS]
        self.phase = 0.0

        self.servo_dof = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]
        self.last_action = np.zeros(m.nu)

        self.base = m.body("base").id
        self.stall = m.actuator_forcerange[:, 1]
        self.load = np.zeros((self.n_substeps, m.nu))

        self.no_touch = [m.geom("body_box").id] + [m.geom(f"{leg}_thigh_cap").id for leg in LEGS]
        self.steps = 0

        self.noise = noise
        self.gyro_bias = np.zeros(3)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(m.nu,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(32,), dtype=np.float32)

    def apply_action(self, action):
        """Action -> servo targets, then 20 ms of physics."""
        action = np.clip(action, -1.0, 1.0)
        target = np.clip(self.stand + self.ACTION_SCALE * action, self.low, self.high)
        self.data.ctrl[:] = target
        for i in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            self.load[i] = np.abs(self.data.actuator_force) / self.stall
        return target

    def servo_angles(self):
        """Current servo angles (rad)."""
        return self.data.qpos[self.servo_qpos]

    def advance_clock(self):
        """Advance the gait clock one step."""
        self.phase = (self.phase + self.CONTROL_DT / self.GAIT_PERIOD) % 1.0

    def should_swing(self):
        """Legs the clock says should swing."""
        leg_phase = (self.phase + self.LEG_OFFSET) % 1.0
        return leg_phase < 0.5

    def feet_on_ground(self):
        """Feet touching the floor."""
        touching = np.zeros(4, dtype=bool)
        for c in self.data.contact[:self.data.ncon]:
            for i, foot in enumerate(self.feet):
                if {c.geom1, c.geom2} == {foot, self.floor}:
                    touching[i] = True
        return touching

    def imu_tilt(self):
        """Down vector in the IMU frame; (0, 0, -1) when level."""
        q = self.data.sensor("imu_quat").data
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        return R.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

    def imu_gyro(self):
        """IMU spin rate (rad/s)."""
        return self.data.sensor("imu_gyro").data.copy()

    def observe(self):
        """The 32 observation numbers."""
        tilt, gyro = self.imu_tilt(), self.imu_gyro()
        angles = self.servo_angles() - self.stand
        speeds = self.data.qvel[self.servo_dof].copy()
        if self.noise:
            r = self.np_random
            tilt = tilt + r.normal(0.0, self.TILT_NOISE, 3)
            gyro = gyro + self.gyro_bias + r.normal(0.0, self.GYRO_NOISE, 3)
            angles = angles + r.normal(0.0, self.ANGLE_NOISE, self.model.nu)
            speeds = speeds + r.normal(0.0, self.SPEED_NOISE, self.model.nu)
        return np.concatenate([
            tilt,
            gyro * self.GYRO_SCALE,
            angles,
            speeds * self.SPEED_SCALE,
            self.last_action,
            [np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)],
        ]).astype(np.float32)

    def reward(self, action):
        """Score this step; return total and per-term values."""
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)
        v = R.T @ d.qvel[0:3]
        yaw_rate = d.qvel[5]
        heading = np.arctan2(R[1, 0], R[0, 0])
        tilt = self.imu_tilt()
        terms = {
            "speed":   np.exp(-((v[0] - self.TARGET_SPEED) / 0.1) ** 2),
            "gait":    np.mean(self.feet_on_ground() != self.should_swing()),
            "upright": tilt[0] ** 2 + tilt[1] ** 2,
            "height":  ((d.qpos[2] - self.STAND_HEIGHT) / 0.02) ** 2,
            "drift":   (v[1] / 0.1) ** 2 + (yaw_rate / 1.0) ** 2,
            "heading": (heading / 0.2) ** 2,
            "smooth":  np.sum((action - self.last_action) ** 2),
            "effort":  np.mean(self.load ** 2),
            "overload": np.mean((np.maximum(0.0, self.load - self.TORQUE_LIMIT) / self.TORQUE_SOFT) ** 2),
        }
        total = sum(self.WEIGHTS[k] * terms[k] for k in terms)
        return total, terms

    def fall_reason(self):
        """Why the robot fell, or ''."""
        if self.data.qpos[2] < self.MIN_HEIGHT:
            return "body too low"
        if -self.imu_tilt()[2] < np.cos(np.radians(self.MAX_TILT_DEG)):
            return "tipped over"
        for c in self.data.contact[:self.data.ncon]:
            if self.floor in (c.geom1, c.geom2) and (c.geom1 in self.no_touch or c.geom2 in self.no_touch):
                return "body or thigh on the floor"
        return ""

    def reset_robot(self):
        """Standing pose, small random nudge, clock at 0."""
        mujoco.mj_resetData(self.model, self.data)
        self.phase, self.last_action = 0.0, np.zeros(self.model.nu)
        for _ in range(10):
            self.apply_action(self.last_action)
        self.data.qvel[0:3] += self.np_random.uniform(-0.05, 0.05, 3)
        self.data.qvel[3:6] += self.np_random.uniform(-0.3, 0.3, 3)
        return self.observe()

    def reset(self, seed=None, options=None):
        """Start a new try."""
        super().reset(seed=seed)
        self.steps = 0
        self.gyro_bias = (self.np_random.uniform(-self.GYRO_BIAS, self.GYRO_BIAS, 3)
                          if self.noise else np.zeros(3))
        return self.reset_robot(), {}

    def step(self, action):
        """One 20 ms action; return obs, reward, terminated, truncated, info."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.apply_action(action)
        r, terms = self.reward(action)
        self.last_action = action
        self.advance_clock()
        self.steps += 1
        why = self.fall_reason()
        if why:
            r += self.FALL_PENALTY
        terminated = bool(why)
        truncated = self.steps >= self.MAX_STEPS and not terminated
        over50 = float(np.mean(self.load > 0.5))
        return self.observe(), float(r), terminated, truncated, {"terms": terms, "fell": why, "over50": over50}


def handmade(env, hip, knee):
    """Hand-made trot for the tests."""
    p = (env.phase + env.LEG_OFFSET) % 1.0
    a = np.zeros(env.model.nu)
    a[HIPS] = -hip * np.cos(2 * np.pi * p)
    a[KNEES] = knee * np.sin(2 * np.pi * p) * (p < 0.5)
    return a


def stand_3s(env, show=False):
    """Hold every servo at 0 for 3 s."""
    m, d = env.model, env.data
    mujoco.mj_resetData(m, d)
    d.ctrl[:] = 0.0
    for step in range(1500):
        mujoco.mj_step(m, d)
        if show and step % 250 == 0:
            print(f"t = {d.time:.2f} s   body height = {d.qpos[2] * 1000:.1f} mm")


def test_step1(env):
    m = env.model
    print("timestep:", m.opt.timestep, "s")
    print("servos:", [m.actuator(i).name for i in range(m.nu)])
    stand_3s(env, show=True)


def test_step2(env):
    stand_3s(env)
    d = env.data
    print(f"control: every {env.CONTROL_DT * 1000:.0f} ms = {env.n_substeps} physics steps per action")
    for k in range(150):
        action = np.zeros(env.model.nu)
        action[HIPS] = 0.6 * np.sin(2 * np.pi * 1.0 * k * env.CONTROL_DT)
        target = env.apply_action(action)
        if k % 12 == 0:
            cmd, real = np.degrees(target[0]), np.degrees(env.servo_angles()[0])
            print(f"t = {d.time:.2f} s   FL hip command {cmd:6.1f} deg   actual {real:6.1f} deg   "
                  f"body height {d.qpos[2] * 1000:.1f} mm")


def test_step3(env):
    mujoco.mj_resetData(env.model, env.data)
    for _ in range(25):
        env.apply_action(np.zeros(env.model.nu))
    env.phase = 0.0
    print("phase   should swing   feet on ground (FL FR RL RR)")
    for k in range(25):
        swing = env.should_swing()
        action = np.zeros(env.model.nu)
        action[KNEES] = 0.8 * swing
        p = env.phase
        env.apply_action(action)
        env.advance_clock()
        if k % 3 == 0:
            up = "+".join(l for l, s in zip(LEGS, swing) if s)
            print(f"{p:.2f}    {up:<12}   " + "  ".join(" on" if t else "off" for t in env.feet_on_ground()))


def test_step4(env):
    d = env.data
    mujoco.mj_resetData(env.model, d)
    env.phase, env.last_action = 0.0, np.zeros(env.model.nu)
    for _ in range(25):
        env.apply_action(env.last_action)
    obs = env.observe()
    print(f"observation: {obs.size} numbers, standing still")
    print("  tilt        ", np.round(obs[0:3], 3))
    print("  gyro (rad/s)", np.round(obs[3:6] / env.GYRO_SCALE, 3))
    print("  servo angles", np.round(obs[6:14], 3))
    print("  servo speeds", np.round(obs[14:22], 3))
    print("  last action ", np.round(obs[22:30], 3))
    print("  clock       ", np.round(obs[30:32], 3))
    print("  raw accel (what your IMU chip reads, m/s^2)", np.round(d.sensor("imu_acc").data, 2))
    print("\nsideways push, 20 N for the first 0.1 s:")
    for k in range(30):
        d.xfrc_applied[env.base, 1] = 20.0 if k < 5 else 0.0
        env.apply_action(env.last_action)
        if k % 3 == 0:
            obs = env.observe()
            print(f"  +{(k + 1) * 20:3d} ms   tilt {np.round(obs[0:3], 3)}   "
                  f"gyro {np.round(obs[3:6] / env.GYRO_SCALE, 2)} rad/s")


def test_step5(env):
    W = env.WEIGHTS
    print(f"average weighted score per step over 3 s (target {env.TARGET_SPEED} m/s):")
    print(f"{'gait':<17}{'m/s':>7}" + "".join(f"{k:>9}" for k in W) + f"{'TOTAL':>9}")
    for name, hip, knee in [("stand still", 0.0, 0.0), ("march in place", 0.0, 1.0),
                            ("trot", 0.2, 1.0), ("big sloppy trot", 0.6, 0.6)]:
        mujoco.mj_resetData(env.model, env.data)
        env.phase, env.last_action = 0.0, np.zeros(env.model.nu)
        for _ in range(25):
            env.apply_action(env.last_action)
        x0, sums, total = env.data.qpos[0], dict.fromkeys(W, 0.0), 0.0
        N = 150
        for _ in range(N):
            a = handmade(env, hip, knee)
            env.apply_action(a)
            r, t = env.reward(a)
            env.last_action = a
            env.advance_clock()
            total += r
            for k in t:
                sums[k] += W[k] * t[k]
        speed = (env.data.qpos[0] - x0) / (N * env.CONTROL_DT)
        print(f"{name:<17}{speed:>7.3f}" + "".join(f"{sums[k] / N:>9.3f}" for k in W) + f"{total / N:>9.3f}")


def play(env, choose_action, push=0.0):
    """Run one try; return steps, score, ending."""
    env.reset_robot()
    total = 0.0
    for step in range(env.MAX_STEPS):
        env.data.xfrc_applied[env.base, 1] = push if 50 <= step < 55 else 0.0
        a = choose_action()
        env.apply_action(a)
        r, _ = env.reward(a)
        env.last_action = a
        env.advance_clock()
        why = env.fall_reason()
        if why:
            return step + 1, total + r + env.FALL_PENALTY, why
        total += r
    return env.MAX_STEPS, total, "time up"


def test_step6(env):
    print(f"whole tries (max {env.MAX_STEPS * env.CONTROL_DT:.0f} s):")
    print(f"{'try':<28}{'lasted':>8}{'score':>9}   ended")
    for name, choose, push in [("stand still", lambda: np.zeros(env.model.nu), 0.0),
                               ("hand-made trot", lambda: handmade(env, 0.2, 1.0), 0.0),
                               ("hand-made trot + 40 N shove", lambda: handmade(env, 0.2, 1.0), 40.0),
                               ("random flailing", lambda: env.np_random.uniform(-1, 1, env.model.nu), 0.0)]:
        n, score, how = play(env, choose, push)
        print(f"{name:<28}{n * env.CONTROL_DT:>7.2f}s{score:>9.1f}   {how}")


def test_step7(_):
    from stable_baselines3.common.env_checker import check_env
    env = TrotEnv()
    check_env(env)
    print("check_env: passed")
    print(f"action space {env.action_space.shape}, observation space {env.observation_space.shape}")
    env.reset(seed=7)
    print("this try's leftover gyro offset (rad/s):", np.round(env.gyro_bias, 3))

    print(f"\n{'try (through reset/step)':<32}{'lasted':>8}{'score':>9}   ended")
    for name, choose in [("random actions", lambda: env.action_space.sample()),
                         ("hand-made trot, noisy sensors", lambda: handmade(env, 0.2, 1.0))]:
        env.reset()
        total, done, n = 0.0, False, 0
        while not done:
            _, r, terminated, truncated, info = env.step(choose())
            total, n, done = total + r, n + 1, terminated or truncated
        print(f"{name:<32}{n * env.CONTROL_DT:>7.2f}s{total:>9.1f}   {info['fell'] or 'time up'}")

    env.reset()
    n, t0 = 0, time.perf_counter()
    while n < 2000:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        n += 1
        if terminated or truncated:
            env.reset()
    sps = n / (time.perf_counter() - t0)
    print(f"\nsim speed: {sps:.0f} actions/s on one CPU core = {sps * env.CONTROL_DT:.0f}x real time")


def test_step10(env):
    W = env.WEIGHTS
    print(f"servo torque as a share of stall over 3 s (overload penalty starts at {env.TORQUE_LIMIT:.0%}):")
    print(f"{'gait':<17}{'m/s':>7}{'avg':>7}{'p95':>7}{'>50%':>7}{'effort':>9}{'overload':>9}{'TOTAL':>9}")
    for name, hip, knee in [("stand still", 0.0, 0.0), ("small trot", 0.2, 0.3),
                            ("trot", 0.2, 1.0), ("big sloppy trot", 0.6, 0.6)]:
        mujoco.mj_resetData(env.model, env.data)
        env.phase, env.last_action = 0.0, np.zeros(env.model.nu)
        for _ in range(25):
            env.apply_action(env.last_action)
        x0, loads, sums, total = env.data.qpos[0], [], dict.fromkeys(W, 0.0), 0.0
        N = 150
        for _ in range(N):
            a = handmade(env, hip, knee)
            env.apply_action(a)
            r, t = env.reward(a)
            env.last_action = a
            env.advance_clock()
            loads.append(env.load.copy())
            total += r
            for k in t:
                sums[k] += W[k] * t[k]
        L = np.concatenate(loads)
        speed = (env.data.qpos[0] - x0) / (N * env.CONTROL_DT)
        print(f"{name:<17}{speed:>7.3f}{L.mean():>7.0%}{np.percentile(L, 95):>7.0%}{(L > 0.5).mean():>7.0%}"
              f"{sums['effort'] / N:>9.3f}{sums['overload'] / N:>9.3f}{total / N:>9.3f}")


if __name__ == "__main__":
    tests = {1: test_step1, 2: test_step2, 3: test_step3, 4: test_step4,
             5: test_step5, 6: test_step6, 7: test_step7, 10: test_step10}
    which = [int(a) for a in sys.argv[1:]] or list(tests)
    env = TrotEnv(noise=False)
    for n in which:
        print(f"\n===== Step {n} test =====")
        tests[n](env)
