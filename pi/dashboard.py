#!/usr/bin/env python3
"""Dashboard: servo sliders + live 15 s sim walk at http://localhost:8765.

  .venv/bin/python pi/dashboard.py --pi <pi-user>@<pi-ip> [--port 8765]
"""
import argparse
import io
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pi_policy import NumpyPolicy                     # noqa: E402

POLICY = os.path.join(ROOT, "policies", "trot_gentle_6M.npz")
WALK_SECONDS = 15
MAX_DEG = 35
NAMES = ["Front-left hip", "Front-left knee", "Front-right hip", "Front-right knee",
         "Rear-left hip", "Rear-left knee", "Rear-right hip", "Rear-right knee"]


class Pi:
    """agent.py on the Pi over SSH, JSON lines both ways."""

    def __init__(self, target):
        self.host, self.proc, self.lock = target, None, threading.Lock()

    def connect(self):
        self.proc = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=5",
             self.host, "cd ~/rl_robot && exec python3 -u agent.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=lambda p=self.proc, q=self.q: [q.put(l) for l in p.stdout] + [q.put(None)],
                         daemon=True).start()

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def ask(self, msg):
        with self.lock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            line = self.q.get(timeout=3)
        if line is None:
            raise ConnectionError("Pi closed the connection")
        return json.loads(line)


class App:
    def __init__(self, host):
        self.pi = Pi(host)
        self.connected, self.raw, self.temps, self.vin, self.target = False, [None] * 8, [None] * 8, None, None
        self.walk = {"running": False, "text": ""}
        self.frame, self.frame_id, self.cv = None, 0, threading.Condition()
        threading.Thread(target=self.poll_pi, daemon=True).start()
        threading.Thread(target=self.walk_sim, args=(0,), daemon=True).start()

    def poll_pi(self):
        if not self.pi.host:
            return
        while True:
            try:
                if not self.pi.alive():
                    self.connected = False
                    self.pi.connect()
                    time.sleep(1)
                    continue
                r = self.pi.ask({"op": "state"})
                if r.get("ok"):
                    self.raw, self.temps, self.vin, self.connected = r["raw"], r["temps"], r["vin"], True
                    if self.target is None and None not in self.raw:
                        self.target = [(p - 500) * 0.24 for p in self.raw]
                time.sleep(0.25)
            except Exception:
                self.connected = False
                if self.pi.alive():
                    self.pi.proc.kill()
                time.sleep(2)

    def move(self, i, deg):
        if not self.connected:
            raise RuntimeError("Pi not connected")
        deg = float(np.clip(deg, -MAX_DEG, MAX_DEG))
        if self.target is not None:
            self.target[i] = deg
        self.pi.ask({"op": "move", "i": i, "raw": round(500 + deg / 0.24), "ms": 120})

    def center_all(self):
        if not self.connected:
            raise RuntimeError("Pi not connected")
        for i in range(8):
            self.pi.ask({"op": "move", "i": i, "raw": 500, "ms": 1000})
        self.target = [0.0] * 8

    def walk_sim(self, seconds):
        import mujoco
        from PIL import Image
        from trot_env import TrotEnv
        try:
            env = TrotEnv(noise=True)
            env.MAX_STEPS = 10 ** 9
            obs, _ = env.reset(seed=random.randrange(10 ** 6))
            pol = NumpyPolicy(POLICY)
            r = mujoco.Renderer(env.model, 360, 480)
            cam = mujoco.MjvCamera()
            cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, env.base
            cam.distance, cam.azimuth, cam.elevation = 1.1, 135, -18

            def show():
                r.update_scene(env.data, cam)
                r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                b = io.BytesIO()
                Image.fromarray(r.render()).save(b, "JPEG", quality=75)
                with self.cv:
                    self.frame, self.frame_id = b.getvalue(), self.frame_id + 1
                    self.cv.notify_all()

            x0, t0, n = env.data.qpos[0], time.perf_counter(), int(seconds / env.CONTROL_DT)
            for k in range(n):
                obs, _, fell, _, info = env.step(pol.act(obs))
                if k % 2 == 0:
                    show()
                cm = 100 * (env.data.qpos[0] - x0)
                self.walk["text"] = f"walking... {(k + 1) * env.CONTROL_DT:.1f} s, {cm:.0f} cm"
                if fell:
                    self.walk["text"] = f"fell after {(k + 1) * env.CONTROL_DT:.1f} s ({info['fell']})"
                    break
                time.sleep(max(0.0, t0 + (k + 1) * env.CONTROL_DT - time.perf_counter()))
            else:
                if n:
                    self.walk["text"] = f"walked {100 * (env.data.qpos[0] - x0):.0f} cm in {seconds} s"
            show()
            r.close()
        except Exception as e:
            self.walk["text"] = f"error: {e}"
        finally:
            self.walk["running"] = False

    def start_walk(self):
        if not self.walk["running"]:
            self.walk.update(running=True, text="starting...")
            threading.Thread(target=self.walk_sim, args=(WALK_SECONDS,), daemon=True).start()

    def state(self):
        return {"connected": self.connected, "host": self.pi.host, "vin": self.vin, "walk": self.walk,
                "servos": [{"name": NAMES[i], "id": i + 1, "temp": self.temps[i],
                            "target": None if self.target is None else round(self.target[i], 1)} for i in range(8)]}


def handler(app):
    page = os.path.join(HERE, "dashboard.html")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                with open(page, "rb") as f:
                    return self.reply(200, f.read(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self.reply(200, app.state())
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with app.cv:
                            app.cv.wait_for(lambda: app.frame_id != last, timeout=1.0)
                            frame, last = app.frame, app.frame_id
                        if frame:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            try:
                if self.path == "/api/move":
                    app.move(int(body["i"]), float(body["deg"]))
                elif self.path == "/api/center":
                    app.center_all()
                elif self.path == "/api/walk":
                    app.start_walk()
                self.reply(200, {"ok": True})
            except Exception as e:
                self.reply(400, {"error": str(e) or "Pi not connected"})

    return H


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pi", default=os.environ.get("PI_TARGET"), help="<pi-user>@<pi-ip> of your robot's Pi")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(App(a.pi)))
    srv.daemon_threads = True
    print(f"BeeBop dashboard: http://localhost:{a.port}", flush=True)
    srv.serve_forever()
