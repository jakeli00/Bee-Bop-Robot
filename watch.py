"""Watch a policy walk: mjpython watch.py [--policy ZIP] [--noise] [--slow X] [--bare]."""
import argparse
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
from trot_env import TrotEnv

HERE = os.path.dirname(os.path.abspath(__file__))
paused = False


def on_key(key):
    """Space pauses."""
    global paused
    if key == 32:
        paused = not paused


def where(env, x0):
    """Forward and sideways cm, heading in deg."""
    R = env.data.xmat[env.base].reshape(3, 3)
    return ((env.data.qpos[0] - x0) * 100, env.data.qpos[1] * 100,
            np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=os.path.join(HERE, "policies", "trot_gentle_6M.zip"))
    p.add_argument("--noise", action="store_true", help="noisy sensors + gyro bias, like the real robot")
    p.add_argument("--seconds", type=float, default=30, help="length of each try")
    p.add_argument("--slow", type=float, default=1, help="slow motion factor (2 = half speed)")
    p.add_argument("--bare", action="store_true", help="model only, with servo sliders")
    a = p.parse_args()
    if a.bare:
        m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "beebop.xml"))
        mujoco.viewer.launch(m, mujoco.MjData(m))
        return
    from stable_baselines3 import PPO

    model = PPO.load(a.policy, device="cpu")
    env = TrotEnv(noise=a.noise)
    env.MAX_STEPS = int(a.seconds / env.CONTROL_DT)
    m, d = env.model, env.data
    print(f"watching {a.policy}  (noise {'on' if a.noise else 'off'}, {a.seconds:g} s tries)")

    with mujoco.viewer.launch_passive(m, d, key_callback=on_key, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.base
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.2, 135, -20
        tries = 0
        while v.is_running():
            tries += 1
            with v.lock():
                obs, _ = env.reset(seed=tries)
            x0, done, why = d.qpos[0], False, ""
            while v.is_running() and not done:
                t0 = time.perf_counter()
                if not paused:
                    action, _ = model.predict(obs, deterministic=True)
                    with v.lock():
                        d.xfrc_applied[:] = 0.0
                        mujoco.mjv_applyPerturbForce(m, d, v.perturb)
                        obs, r, terminated, truncated, info = env.step(action)
                    done, why = terminated or truncated, info["fell"]
                    fwd, side, head = where(env, x0)
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                 "try\ntime\nforward\nsideways\nheading",
                                 f"{tries}\n{env.steps * env.CONTROL_DT:.1f} s\n{fwd:.0f} cm\n"
                                 f"{side:.1f} cm\n{head:.1f} deg"))
                v.sync()
                time.sleep(max(0.0, env.CONTROL_DT * a.slow - (time.perf_counter() - t0)))
            if done:
                fwd, side, head = where(env, x0)
                print(f"try {tries}: {'FELL (' + why + ')' if why else 'ok'} after {env.steps * env.CONTROL_DT:.1f} s | "
                      f"forward {fwd:.0f} cm | sideways {side:.1f} cm | heading {head:.1f} deg")


if __name__ == "__main__":
    main()
