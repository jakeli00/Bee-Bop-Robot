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
MAX_DEG = 90
NAMES = ["Front-left hip", "Front-left knee", "Front-right hip", "Front-right knee",
         "Rear-left hip", "Rear-left knee", "Rear-right hip", "Rear-right knee"]


class Pi:
    """robot.py agent on the Pi over SSH, JSON lines both ways."""

    def __init__(self, target):
        self.host, self.proc, self.lock = target, None, threading.Lock()

    def connect(self):
        self.proc = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=5",
             self.host, "cd ~/rl_robot && exec python3 -u robot.py agent"],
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
        self.torque = [None] * 8
        self.walk = {"running": False, "text": ""}
        self.frame, self.frame_id, self.cv = None, 0, threading.Condition()
        threading.Thread(target=self.poll_pi, daemon=True).start()
        self.deg, self.topview, self.hips = [None] * 8, None, {}
        threading.Thread(target=self.walk_sim, args=(0,), daemon=True).start()
        threading.Thread(target=self.render_topview, daemon=True).start()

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
                    self.deg = r.get("deg", [None] * 8)
                    self.torque = r.get("torque", [None] * 8)
                    if self.target is None and None not in r["deg"]:
                        self.target = list(r["deg"])
                time.sleep(0.25)
            except Exception:
                self.connected = False
                if self.pi.alive():
                    self.pi.proc.kill()
                time.sleep(2)

    def move(self, i, deg):
        if not self.connected:
            raise RuntimeError("Pi not connected")
        r = self.pi.ask({"op": "angle", "i": i, "deg": float(np.clip(deg, -MAX_DEG, MAX_DEG))})
        if not r.get("ok"):
            raise RuntimeError(r.get("err", "Pi error"))
        self.target = r["targets"]

    def center_all(self):
        if not self.connected:
            raise RuntimeError("Pi not connected")
        r = self.pi.ask({"op": "stand"})
        if not r.get("ok"):
            raise RuntimeError(r.get("err", "Pi error"))
        self.target = r["targets"]

    def agent(self, msg):
        """Pass a torque op to the Pi."""
        if not self.connected:
            raise RuntimeError("Pi not connected")
        r = self.pi.ask(msg)
        if not r.get("ok"):
            raise RuntimeError(r.get("err", "Pi error"))
        if "targets" in r:
            self.target = r["targets"]
        if msg["op"] == "torque":
            self.torque = [1 if msg.get("on") else 0] * 8
        return r

    def set_zero(self):
        if not self.connected:
            raise RuntimeError("Pi not connected")
        r = self.pi.ask({"op": "set_zero"})
        if not r.get("ok"):
            raise RuntimeError(r.get("err", "Pi error"))
        self.target = r["targets"]
        with open(os.path.join(HERE, "calib.json"), "w") as f:
            json.dump(r["calib"], f, indent=1)
        return r["changes"]

    def render_topview(self):
        """Top-down render of the model, plus each hip's pixel position."""
        import math
        import mujoco
        from PIL import Image
        from trot_env import TrotEnv
        env = TrotEnv(noise=False)
        env.reset(seed=0)
        m, d = env.model, env.data
        W, H, dist = 520, 440, 1.0
        r = mujoco.Renderer(m, H, W)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        look = d.body("base").xpos.copy()
        look[2] = 0.0
        cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = look, dist, -90, 0
        r.update_scene(d, cam)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        b = io.BytesIO()
        Image.fromarray(r.render()).save(b, "JPEG", quality=85)
        r.close()
        f = (H / 2) / math.tan(math.radians(m.vis.global_.fovy) / 2)
        campos = look + np.array([0, 0, dist])

        def px(p):
            v = np.asarray(p) - campos
            return [round(W / 2 - f * v[1] / -v[2]), round(H / 2 - f * v[0] / -v[2])]

        self.hips = {leg: px(d.body(f"{leg}_thigh").xpos) for leg in ("FL", "FR", "RL", "RR")}
        self.hips["nose"] = px(d.body("base").xpos + np.array([0.2, 0, 0]))
        self.topview = b.getvalue()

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
                "hips": self.hips, "torque": self.torque,
                "servos": [{"name": NAMES[i], "id": i + 1, "temp": self.temps[i], "deg": self.deg[i],
                            "target": None if self.target is None else round(self.target[i], 1)} for i in range(8)]}


def handler(app):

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
                return self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self.reply(200, app.state())
            if self.path == "/topview.jpg" and app.topview:
                return self.reply(200, app.topview, "image/jpeg")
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
                elif self.path == "/api/set_zero":
                    return self.reply(200, {"ok": True, "changes": app.set_zero()})
                elif self.path == "/api/walk":
                    app.start_walk()
                elif self.path == "/api/torque":
                    return self.reply(200, app.agent({"op": self.path[5:], **body}))
                self.reply(200, {"ok": True})
            except Exception as e:
                self.reply(400, {"error": str(e) or "Pi not connected"})

    return H


PAGE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BeeBop</title>
<style>
  body { margin: 0; padding: 20px 24px; font: 14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #f5f6f8; color: #1d232b; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  h2 { font-size: 14px; margin: 0 0 10px; }
  #status { color: #6b7480; margin: 0 0 16px; }
  #status.ok { color: #1f9d55; } #status.bad { color: #d23b3b; }
  .wrap { display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start; }
  .box { background: #fff; border: 1px solid #e3e6eb; border-radius: 10px; padding: 16px; }
  .servos { flex: 1 1 380px; }
  .sim { flex: 1 1 420px; }
  .top { flex: 1 1 420px; }
  .legs { flex: 1 1 100%; }
  .stage { position: relative; display: grid; grid-template-columns: minmax(250px, 300px) minmax(320px, 520px) minmax(250px, 300px);
           grid-template-rows: auto auto; gap: 28px 36px; justify-content: center; align-items: center; }
  .stage .view { grid-column: 2; grid-row: 1 / 3; position: relative; }
  .stage .view img { aspect-ratio: 520 / 440; }
  .nose { position: absolute; color: #fff; font-size: 11px; font-weight: 700; letter-spacing: .08em; transform: translate(-50%, -100%); }
  #tails { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; z-index: 1; }
  #tails path { fill: #fff; stroke: #d5d9df; stroke-width: 1; }
  #tails circle { fill: #2f6fec; stroke: #fff; stroke-width: 2; }
  .card { position: relative; z-index: 2; background: #fff; border: 1px solid #d5d9df; border-radius: 12px;
          padding: 12px 14px 8px; box-shadow: 0 4px 14px rgba(20, 30, 45, .08); }
  .card h3 { margin: 0 0 6px; font-size: 11px; letter-spacing: .08em; color: #6b7480; }
  .srv { display: grid; grid-template-columns: 38px 1fr 50px 46px; gap: 8px; align-items: center; padding: 4px 0; }
  .srv .t { font-size: 12px; text-align: right; font-variant-numeric: tabular-nums; }
  .srv .t::before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 4px;
                    background: var(--c, #ccc); vertical-align: 1px; }
  .srv .v { font-variant-numeric: tabular-nums; text-align: right; }
  input[type=range] { width: 100%; accent-color: #2f6fec; }
  button { font: inherit; padding: 7px 14px; border-radius: 7px; border: 1px solid #2f6fec; background: #2f6fec;
           color: #fff; font-weight: 600; cursor: pointer; margin-top: 12px; }
  button.plain { background: #fff; color: #1d232b; border-color: #d5d9df; font-weight: 400; }
  button:disabled { opacity: .45; cursor: default; }
  button.on { background: #1f9d55; border-color: #1f9d55; }
  button.off { background: #d23b3b; border-color: #d23b3b; }
  img { width: 100%; aspect-ratio: 4 / 3; background: #222; border-radius: 8px; display: block; }
  #walktext { margin-left: 10px; color: #6b7480; }
</style>
</head>
<body>
<h1>BeeBop</h1>
<p id="status">Pi: connecting...</p>
<div class="wrap">
  <div class="box legs">
    <h2>Legs <span class="t" style="font-weight:400;color:#6b7480">(degrees from standing, top view)</span></h2>
    <div class="stage" id="stage">
      <svg id="tails"></svg>
      <div class="view" id="view"><img src="/topview.jpg" alt="top view"><span class="nose" id="nose">FRONT</span></div>
    </div>
    <button class="off" id="torque">Torque</button>
    <button class="plain" id="center">Standing pose</button>
    <button class="plain" id="setzero">Save as standing pose</button>
    <div id="zeromsg" class="t" style="margin-top:8px"></div>
  </div>
  <div class="box sim">
    <h2>Trained walk (MuJoCo)</h2>
    <img src="/stream" alt="sim">
    <button id="walk">Run walk (15 s)</button><span id="walktext"></span>
  </div>
</div>
<script>
let st = null, busy = -1, last = {}, timer = {};
const LEGS = [["FL", "FRONT LEFT", 1, 1], ["FR", "FRONT RIGHT", 3, 1], ["RL", "REAR LEFT", 1, 2], ["RR", "REAR RIGHT", 3, 2]];
const stage = document.getElementById("stage");
for (const [leg, title, col, row] of LEGS) {
  const k = LEGS.findIndex(l => l[0] === leg) * 2;
  stage.insertAdjacentHTML("beforeend", `<div class="card" id="c${leg}" style="grid-column:${col};grid-row:${row}">
    <h3>${title}</h3>` + [[k, "Hip"], [k + 1, "Knee"]].map(([i, lab]) => `<div class="srv"><span id="n${i}">${lab}</span>
    <input type="range" id="s${i}" min="-90" max="90" step="0.5" value="0"><span class="v" id="v${i}">–</span>
    <span class="t" id="t${i}"></span></div>`).join("") + `</div>`);
}
for (let i = 0; i < 8; i++) {
  const s = document.getElementById("s" + i);
  s.oninput = () => { busy = i; document.getElementById("v" + i).textContent = fmt(+s.value); send(i, +s.value); };
  s.onchange = () => { send(i, +s.value, true); setTimeout(() => busy = -1, 400); };
}
const fmt = d => (d > 0 ? "+" : "") + d.toFixed(1) + "°";
const post = (path, body = {}) => fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
                                               body: JSON.stringify(body)});
function send(i, deg, now = false) {
  clearTimeout(timer[i]);
  const t = performance.now();
  if (now || !last[i] || t - last[i] > 80) { last[i] = t; post("/api/move", {i, deg}); }
  else timer[i] = setTimeout(() => send(i, deg, true), 80);
}
document.getElementById("center").onclick = () => post("/api/center");
document.getElementById("torque").onclick = () =>
  post("/api/torque", {on: !(st && st.torque.some(x => x === 1))});
document.getElementById("setzero").onclick = async () => {
  if (!confirm("Save where every servo is now as the new standing pose (0 deg)?")) return;
  const r = await (await post("/api/set_zero")).json();
  const names = ["FL hip", "FL knee", "FR hip", "FR knee", "RL hip", "RL knee", "RR hip", "RR knee"];
  document.getElementById("zeromsg").textContent = r.changes
    ? "Saved on the Pi and in pi/calib.json. Zero moved: " + r.changes.map((c, i) => `${names[i]} ${c > 0 ? "+" : ""}${c}°`).join(", ")
    : "Not saved: " + (r.error || "error");
};
document.getElementById("walk").onclick = () => post("/api/walk");

async function poll() {
  try {
    st = await (await fetch("/api/state")).json();
    const s = document.getElementById("status");
    const hot = Math.max(...st.servos.map(x => x.temp ?? 0));
    s.textContent = st.connected
      ? `Pi connected · battery ${st.vin ? (st.vin / 1000).toFixed(2) + " V" : "–"} · hottest servo ${hot} °C`
      : st.host ? `Pi ${st.host} not connected (is it powered?) · the sim still works` : `No Pi set (start with --pi <pi-user>@<pi-ip>) · the sim still works`;
    s.className = st.connected ? "ok" : "bad";
    st.servos.forEach((x, i) => {
      const tc = document.getElementById("t" + i);
      tc.textContent = x.temp == null ? "" : x.temp + " °C";
      tc.style.setProperty("--c", x.temp == null ? "#ccc" : x.temp >= 55 ? "#d23b3b" : x.temp >= 45 ? "#c77d0a" : "#1f9d55");
      tc.title = `ID ${x.id} · actual ${x.deg == null ? "–" : fmt(x.deg)}`;
      const sl = document.getElementById("s" + i);
      sl.disabled = !st.connected;
      if (busy !== i && x.target != null) { sl.value = x.target; document.getElementById("v" + i).textContent = fmt(x.target); }
    });
    document.getElementById("center").disabled = !st.connected;
    const tq = document.getElementById("torque"), n = st.torque.filter(x => x === 1).length;
    tq.disabled = !st.connected;
    tq.className = n ? "on" : "off";
    tq.textContent = n && n < 8 ? `Torque ${n}/8` : "Torque";
    tq.title = n ? "On: click to turn off (robot drops if standing)" : "Off: click to turn on (holds legs where they are)";
    document.getElementById("setzero").disabled = !st.connected;
    document.getElementById("walk").disabled = st.walk.running;
    document.getElementById("walktext").textContent = st.walk.text;
  } catch (e) {}
  setTimeout(poll, 300);
}
function drawTails() {
  if (!st || !st.hips || !st.hips.FL) return;
  const S = stage.getBoundingClientRect(), V = document.getElementById("view").getBoundingClientRect();
  const sc = V.width / 520, P = ([x, y]) => [V.left - S.left + x * sc, V.top - S.top + y * sc];
  const [nx, ny] = P(st.hips.nose), n = document.getElementById("nose");
  n.style.left = (nx - (V.left - S.left)) + "px"; n.style.top = (ny - (V.top - S.top) - 6) + "px";
  let out = "";
  for (const [leg] of LEGS) {
    const [hx, hy] = P(st.hips[leg]), C = document.getElementById("c" + leg).getBoundingClientRect();
    const left = C.left - S.left < hx, ex = left ? C.right - S.left - 1 : C.left - S.left + 1;
    const cy = Math.min(Math.max(hy, C.top - S.top + 30), C.bottom - S.top - 30);
    out += `<path d="M${ex},${cy - 14} L${hx},${hy} L${ex},${cy + 14} Z"/><circle cx="${hx}" cy="${hy}" r="6"/>`;
  }
  document.getElementById("tails").innerHTML = out;
}
setInterval(drawTails, 300);
window.addEventListener("resize", drawTails);
poll();
</script>
</body>
</html>
'''


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pi", default=os.environ.get("PI_TARGET"), help="<pi-user>@<pi-ip> of your robot's Pi")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(App(a.pi)))
    srv.daemon_threads = True
    print(f"BeeBop dashboard: http://localhost:{a.port}", flush=True)
    srv.serve_forever()
