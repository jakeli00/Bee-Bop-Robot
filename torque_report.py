"""Per-servo torque table and the 50 %-of-stall check.

  python torque_report.py [--policy <zip>] [--noise] [--seconds 30]
"""
import argparse
import os
import numpy as np
import mujoco
from stable_baselines3 import PPO
from trot_env import TrotEnv

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["FL_hip", "FL_knee", "FR_hip", "FR_knee", "RL_hip", "RL_knee", "RR_hip", "RR_knee"]


def record(policy, noise, seconds, seed):
    """Walk; return per-2-ms command and current, % of stall."""
    env = TrotEnv(noise=noise)
    env.MAX_STEPS = int(seconds / env.CONTROL_DT)
    m, d = env.model, env.data
    damping = m.dof_damping[env.servo_dof]
    command, current = [], []
    obs, _ = env.reset(seed=seed)
    for n in range(env.MAX_STEPS):
        action, _ = policy.predict(obs, deterministic=True)
        action = np.clip(action, -1.0, 1.0)
        d.ctrl[:] = np.clip(env.stand + env.ACTION_SCALE * action, env.low, env.high)
        for i in range(env.n_substeps):
            mujoco.mj_step(m, d)
            env.load[i] = np.abs(d.actuator_force) / env.stall
            command.append(np.abs(d.actuator_force) / env.stall)
            current.append(np.abs(d.actuator_force - damping * d.qvel[env.servo_dof]) / env.stall)
        env.last_action = action

        env.advance_clock()
        env.steps += 1
        why = env.fall_reason()
        if why:
            print(f"FELL after {env.steps * env.CONTROL_DT:.1f} s: {why}")
            break
        obs = env.observe()
    skip = int(0.5 / m.opt.timestep)
    return np.array(command[skip:]) * 100, np.array(current[skip:]) * 100


def table(name, L):
    over = (L > 50).mean(axis=0) * 100
    print(f"\n{name}:  servo | RMS %  p95 %  peak % | time over 50 %")
    for i, nm in enumerate(NAMES):
        c = L[:, i]
        print(f"{'':>{len(name) + 1}}{nm:>8} | {np.sqrt((c ** 2).mean()):5.1f} {np.percentile(c, 95):6.1f} {c.max():7.1f} | "
              f"{over[i]:5.1f} {'ok' if over[i] <= 5 else 'OVER'}")
    print(f"{'':>{len(name) + 1}}{'ALL':>8} | {np.sqrt((L ** 2).mean()):5.1f} {np.percentile(L, 95):6.1f} {L.max():7.1f} | "
          f"{(L > 50).mean() * 100:5.1f}   -> goal {'MET' if over.max() <= 5 else 'NOT met'} "
          f"(worst servo {over.max():.1f} % of the time over 50 %)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=os.path.join(HERE, "policies", "trot_gentle_6M.zip"))
    p.add_argument("--noise", action="store_true", help="noisy sensors, like the real robot")
    p.add_argument("--seconds", type=float, default=30)
    a = p.parse_args()
    command, current = record(PPO.load(a.policy, device="cpu"), a.noise, a.seconds, seed=123)
    print(f"{a.policy}, {a.seconds:g} s walk, noise {'on' if a.noise else 'off'}")
    table("command", command)
    table("current", current)
