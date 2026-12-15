"""Trained policy in numpy for the Pi, plus the exact 32-number observation.

  python pi_policy.py [--policy <zip>]      export the .npz and check it (needs stable-baselines3)
"""
import argparse
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

CONTROL_DT = 0.02
ACTION_SCALE = 0.5
GAIT_PERIOD = 0.5
GYRO_SCALE = 0.25
SPEED_SCALE = 0.05
SERVOS = ["FL_hip", "FL_knee_servo", "FR_hip", "FR_knee_servo",
          "RL_hip", "RL_knee_servo", "RR_hip", "RR_knee_servo"]
LOW = np.array([-1.18682, -1.32645] * 4)
HIGH = np.array([1.39626, 2.65290] * 4)


def build_obs(tilt, gyro, angles, speeds, last_action, phase):
    """The 32 observation numbers, in trot_env.observe() order."""
    return np.concatenate([tilt, np.asarray(gyro) * GYRO_SCALE, angles, np.asarray(speeds) * SPEED_SCALE,
                           last_action, [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]]).astype(np.float32)


def targets(action):
    """Action -> 8 servo targets, rad from standing."""
    return np.clip(ACTION_SCALE * np.clip(action, -1.0, 1.0), LOW, HIGH)


class NumpyPolicy:
    """Policy network without torch, deterministic."""

    def __init__(self, npz_path):
        w = np.load(npz_path)
        self.hidden = [(w["W0"], w["b0"]), (w["W1"], w["b1"])]
        self.out = (w["W2"], w["b2"])

    def act(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        for W, b in self.hidden:
            x = W @ x + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        W, b = self.out
        return np.clip(W @ x + b, -1.0, 1.0)


def export(zip_path, npz_path):
    """Copy SB3 zip weights into a numpy .npz."""
    from stable_baselines3 import PPO
    sd = {k: v.numpy() for k, v in PPO.load(zip_path, device="cpu").policy.state_dict().items()}
    np.savez(npz_path,
             W0=sd["mlp_extractor.policy_net.0.weight"], b0=sd["mlp_extractor.policy_net.0.bias"],
             W1=sd["mlp_extractor.policy_net.2.weight"], b1=sd["mlp_extractor.policy_net.2.bias"],
             W2=sd["action_net.weight"], b2=sd["action_net.bias"])


def check(zip_path, npz_path):
    """Check the numpy policy and build_obs against SB3 and trot_env."""
    from stable_baselines3 import PPO
    from trot_env import TrotEnv
    model, pol = PPO.load(zip_path, device="cpu"), NumpyPolicy(npz_path)
    env = TrotEnv(noise=False)
    assert np.allclose(env.low, LOW) and np.allclose(env.high, HIGH), "servo limits differ from beebop.xml"
    assert (env.CONTROL_DT, env.ACTION_SCALE, env.GAIT_PERIOD, env.GYRO_SCALE, env.SPEED_SCALE) == \
           (CONTROL_DT, ACTION_SCALE, GAIT_PERIOD, GYRO_SCALE, SPEED_SCALE), "constants differ from trot_env.py"

    rand = np.random.default_rng(0).normal(0, 1, (2000, 32)).astype(np.float32)
    worst_rand = max(np.abs(model.predict(o, deterministic=True)[0] - pol.act(o)).max() for o in rand)

    obs, _ = env.reset(seed=123)
    x0, worst_obs, worst_walk = env.data.qpos[0], 0.0, 0.0
    for n in range(500):
        mine = build_obs(env.imu_tilt(), env.imu_gyro(), env.servo_angles() - env.stand,
                         env.data.qvel[env.servo_dof], env.last_action, env.phase)
        worst_obs = max(worst_obs, np.abs(mine - obs).max())
        a = pol.act(obs)
        worst_walk = max(worst_walk, np.abs(model.predict(obs, deterministic=True)[0] - a).max())
        obs, r, te, tr, info = env.step(a)
        if te or tr:
            break
    print(f"random inputs:  biggest action difference {worst_rand:.1e}")
    print(f"10 s walk:      biggest action difference {worst_walk:.1e}, biggest observation difference {worst_obs:.1e}")
    print(f"                walked {(env.data.qpos[0] - x0) * 100:.1f} cm on the numpy policy, "
          f"{'FELL: ' + info['fell'] if info['fell'] else 'no fall'}")
    ok = worst_rand < 1e-4 and worst_walk < 1e-4 and worst_obs < 1e-6 and not info["fell"]
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=os.path.join(HERE, "policies", "trot_gentle_6M.zip"))
    a = p.parse_args()
    npz = os.path.splitext(a.policy)[0] + ".npz"
    export(a.policy, npz)
    print(f"{a.policy} -> {npz} ({os.path.getsize(npz) / 1024:.0f} KB)")
    check(a.policy, npz)
