"""Train the trot policy with PPO.

  python train.py [--steps N] [--envs N] [--name NAME] [--resume ZIP] [--std S]
  tensorboard --logdir runs
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from trot_env import TrotEnv

HERE = os.path.dirname(os.path.abspath(__file__))


class RewardTerms(BaseCallback):
    """Log reward terms and fall rate to TensorBoard."""

    def _on_rollout_start(self):
        self.sums, self.n, self.ends, self.falls, self.over50 = {}, 0, 0, 0, 0.0

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            for k, v in info["terms"].items():
                self.sums[k] = self.sums.get(k, 0.0) + TrotEnv.WEIGHTS[k] * v
            self.over50 += info["over50"]
            self.n += 1
            if done:
                self.ends += 1
                self.falls += bool(info["fell"])
        return True

    def _on_rollout_end(self):
        for k, v in self.sums.items():
            self.logger.record(f"terms/{k}", v / max(self.n, 1))
        self.logger.record("torque/time_over_50pct", self.over50 / max(self.n, 1))
        if self.ends:
            self.logger.record("terms/fall_rate", self.falls / self.ends)


def evaluate(model, seconds=10):
    """Run the policy once, no noise; print how it walked."""
    env = TrotEnv(noise=False)
    obs, _ = env.reset(seed=123)
    x0, total, info = env.data.qpos[0], 0.0, {"fell": ""}
    for n in range(1, int(seconds / env.CONTROL_DT) + 1):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, info = env.step(action)
        total += r
        if terminated or truncated:
            break
    dist = env.data.qpos[0] - x0
    print(f"\nevaluation: lasted {n * env.CONTROL_DT:.2f} s, walked {dist * 100:.1f} cm forward "
          f"({dist / (n * env.CONTROL_DT):.3f} m/s, target {env.TARGET_SPEED}), sideways {env.data.qpos[1] * 100:.1f} cm, "
          f"score {total:.1f}, ended: {info['fell'] or 'time up'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5_000_000, help="total actions to train on, all robots together")
    p.add_argument("--envs", type=int, default=16, help="robots simulated in parallel (one CPU core each)")
    p.add_argument("--name", default="trot", help="name for the saved policy and the TensorBoard run")
    p.add_argument("--resume", default="", help="keep training this saved policy (e.g. policies/trot.zip)")
    p.add_argument("--std", type=float, default=0.0, help="with --resume: reset the exploration noise to this (e.g. 0.1)")
    a = p.parse_args()
    torch.set_num_threads(4)

    env = make_vec_env(TrotEnv, n_envs=a.envs, seed=0, vec_env_cls=SubprocVecEnv)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    if a.resume:
        model = PPO.load(a.resume, env=env, device="cpu", tensorboard_log=os.path.join(HERE, "runs"))
        print(f"continuing from {a.resume}")
        if a.std > 0:
            with torch.no_grad():
                model.policy.log_std.fill_(float(np.log(a.std)))
            print(f"exploration noise reset to +-{a.std}")
    else:
        model = new_model(env)

    out = os.path.join(HERE, "policies")
    checkpoints = CheckpointCallback(save_freq=max(500_000 // a.envs, 1),
                                     save_path=os.path.join(out, f"{a.name}_checkpoints"), name_prefix=a.name)
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=CallbackList([RewardTerms(), checkpoints]), tb_log_name=a.name)
    model.save(os.path.join(out, a.name))
    env.close()
    print(f"\ntrained {a.steps:,} steps in {(time.time() - t0) / 60:.1f} min -> {os.path.join(out, a.name)}.zip")
    evaluate(model)


def new_model(env):
    """Fresh PPO policy, run-1 settings."""
    return PPO(
        "MlpPolicy", env,
        n_steps=1024,
        batch_size=4096,
        n_epochs=5,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                           activation_fn=torch.nn.ELU,
                           log_std_init=-1.0),
        tensorboard_log=os.path.join(HERE, "runs"),
        device="cpu",
        seed=0,
        verbose=1,
    )


if __name__ == "__main__":
    main()
