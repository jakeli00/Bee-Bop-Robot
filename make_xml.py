"""Build beebop.xml from parts.json, masses.csv and joints.json.

  python make_xml.py      rerun after editing masses.csv
"""
import csv, json, math, os, struct
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
CORNERS = ("FL", "FR", "RL", "RR")

KP = 30.0
DAMPING = None
ARMATURE = 0.005
PASSIVE_DAMPING = 0.01
FOOT_FRICTION = "1.0 0.005 0.0001"
TIMESTEP = 0.002
LOOP_SOLREF = "0.004 1"
LOOP_SOLIMP = "0.999 0.9999 0.001"


def v(x, n=6):
    return " ".join(f"{float(a):.{n}g}" for a in x)


def read_stl(path):
    with open(path, "rb") as fh:
        data = fh.read()
    n = struct.unpack_from("<I", data, 80)[0]
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(np.float64)


def unit_density(t):
    """Closed mesh -> volume, centroid, second moment."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    V = det.sum() / 6.0
    com = (det[:, None] * (a + b + c)).sum(0) / 24.0 / V
    s = a + b + c
    C = (det[:, None, None] * (np.einsum("ni,nj->nij", a, a) + np.einsum("ni,nj->nij", b, b)
                               + np.einsum("ni,nj->nij", c, c) + np.einsum("ni,nj->nij", s, s))).sum(0) / 120.0
    return V, com, C


def compute_links():
    """Mass, centre of mass and inertia of every link."""
    P = json.load(open(os.path.join(D, "parts.json")))
    with open(os.path.join(D, "masses.csv"), newline="") as fh:
        grams = {r["part"]: float(r["grams_each"]) for r in csv.DictReader(fh)}
    cache, links = {}, {}
    for i in P["instances"]:
        m = grams[i["part"]] / 1000.0
        R, t = np.asarray(i["rot"]), np.asarray(i["pos_mm"]) / 1000.0
        if i["mesh"]:
            if i["mesh"] not in cache:
                tri = read_stl(os.path.join(D, i["mesh"])) / 1000.0
                V, c, C = unit_density(tri)
                Ccom = C / V - np.outer(c, c)
                cache[i["mesh"]] = (c, Ccom)
            c, Ccom = cache[i["mesh"]]
            cw = R @ c + t
            Cw = m * (R @ Ccom @ R.T)
        else:
            cw, Cw = t, np.zeros((3, 3))
        L = links.setdefault(i["link"], dict(m=0.0, mc=np.zeros(3), parts=[], items=[]))
        L["m"] += m; L["mc"] += m * cw; L["items"].append((m, cw, Cw)); L["parts"].append(i["name"])
    out = {}
    for name, L in sorted(links.items()):
        com = L["mc"] / L["m"]
        C = np.zeros((3, 3))
        for m, cw, Cw in L["items"]:
            d = cw - com
            C += Cw + m * np.outer(d, d)
        I = np.trace(C) * np.eye(3) - C
        out[name] = dict(mass_kg=round(L["m"], 5), com_m=[round(v, 6) for v in com],
                         fullinertia=[float(f"{v:.6e}") for v in (I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])],
                         parts=L["parts"])
    total = sum(v["mass_kg"] for v in out.values())
    print(f"total {total * 1000:.0f} g")
    for name, v in out.items():
        print(f"  {name:10s} {v['mass_kg'] * 1000:8.1f} g   com {np.round(np.asarray(v['com_m']) * 1000, 1)} mm   "
              f"{len(v['parts'])} parts")
    return out


def placed_points(inst):
    t = read_stl(os.path.join(D, inst["mesh"])).reshape(-1, 3)
    return t @ np.asarray(inst["rot"]).T + np.asarray(inst["pos_mm"])


def material(part):
    if part == "HTD-35H":
        return "servo"
    if part.startswith("lipo"):
        return "battery"
    if part in ("rpi4b_v2", "buslinker_v3", "regulator_5v"):
        return "board"
    if part == "lf_lcd_module":
        return "screen"
    if part.startswith(("hw_bearing", "hw_pushrod")):
        return "metal"
    if part.startswith("lf_band"):
        return "rubber"
    return "printed"


def main():
    P = json.load(open(os.path.join(D, "parts.json")))
    LJ = compute_links()
    J = json.load(open(os.path.join(D, "joints.json")))
    servo = J["servo"]
    tau = servo["stall_torque_Nm"]
    damping = tau / servo["speed_rad_s"]
    lim = J["limits_from_cad_map"]
    rng = {"hip": lim["hip_deg"], "knee": lim["knee_joint_deg"], "crank": lim["knee_servo_deg"]}
    h0 = P["standing_height_mm"] / 1000.0 + 0.001

    origin = {"body": np.zeros(3)}
    pts = {}
    for c in CORNERS:
        p = {k: np.asarray(x) / 1000.0 for k, x in J["legs"][c]["points_mm"].items()}
        pts[c] = p
        origin[f"{c}_thigh"] = p["hip_axis"]; origin[f"{c}_shin"] = p["knee_pin"]
        origin[f"{c}_crank"] = p["knee_servo_axis"]; origin[f"{c}_rod"] = p["crank_pin"]

    by_link = {}
    for i in P["instances"]:
        by_link.setdefault(i["link"], []).append(i)

    def inertial(link):
        L = LJ[link]
        com = np.asarray(L["com_m"]) - origin[link]
        return f'<inertial pos="{v(com)}" mass="{L["mass_kg"]:.6g}" fullinertia="{v(L["fullinertia"])}"/>'

    def visuals(link, ind):
        out = []
        for i in by_link.get(link, []):
            if not i["mesh"]:
                continue
            pos = np.asarray(i["pos_mm"]) / 1000.0 - origin[link]
            q = i["quat_wxyz"]
            qa = "" if np.allclose(q, [1, 0, 0, 0]) else f' quat="{v(q)}"'
            out.append(f'{ind}<geom class="visual" name="vis_{i["name"].replace("/", "_")}" mesh="{i["part"]}" '
                       f'material="{material(i["part"])}" pos="{v(pos)}"{qa}/>')
        return "\n".join(out)

    def ymid(link, prefix):
        inst = [i for i in by_link[link] if i["part"].startswith(prefix)]
        y = np.concatenate([placed_points(i)[:, 1] for i in inst]) / 1000.0
        return float(y.min() + y.max()) / 2.0

    shell = np.concatenate([placed_points(i) for i in by_link["body"]
                            if i["part"].startswith(("lf_chassis", "lf_top_plate"))]) / 1000.0
    blo, bhi = shell.min(0), shell.max(0)

    xml = []
    a = xml.append
    a('<mujoco model="beebop">')
    a('  <!-- generated by make_xml.py from parts.json, masses.csv, joints.json; edit masses.csv and rerun -->')
    a('  <compiler angle="radian" meshdir="meshes" autolimits="true"/>')
    a(f'  <option timestep="{TIMESTEP}" integrator="implicitfast"/>')
    a('  <visual><global offwidth="1600" offheight="1200"/><quality shadowsize="4096"/></visual>')
    a('  <default>')
    a('    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="1"/></default>')
    a(f'    <default class="collision"><geom contype="2" conaffinity="1" group="3" rgba="0.9 0.4 0.2 0.35" '
      f'friction="{FOOT_FRICTION}"/></default>')
    a(f'    <default class="servo"><joint axis="0 -1 0" damping="{damping:.4g}" armature="{ARMATURE}"/>'
      f'<position kp="{KP}" forcerange="{-tau:.4g} {tau:.4g}"/></default>')
    a(f'    <default class="passive"><joint axis="0 -1 0" damping="{PASSIVE_DAMPING}"/></default>')
    a('  </default>')
    a('  <asset>')
    a('    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.65 0.8" rgb2="0.15 0.18 0.25" width="512" height="512"/>')
    a('    <texture name="grid" type="2d" builtin="checker" rgb1="0.32 0.34 0.38" rgb2="0.26 0.28 0.31" width="512" height="512"/>')
    a('    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>')
    for name, rgba in (("printed", "0.78 0.79 0.82 1"), ("servo", "0.12 0.12 0.13 1"), ("battery", "0.15 0.3 0.65 1"),
                       ("board", "0.1 0.45 0.2 1"), ("screen", "0.05 0.05 0.08 1"), ("metal", "0.7 0.7 0.72 1"),
                       ("rubber", "0.2 0.2 0.2 1")):
        a(f'    <material name="{name}" rgba="{rgba}"/>')
    for part in sorted({i["part"] for i in P["instances"] if i["mesh"]}):
        mesh = next(i["mesh"] for i in P["instances"] if i["part"] == part)
        a(f'    <mesh name="{part}" file="{os.path.basename(mesh)}" scale="0.001 0.001 0.001"/>')
    a('  </asset>')

    a('  <worldbody>')
    a('    <light name="sun" pos="0.4 -0.6 1.5" dir="-0.3 0.4 -1" directional="true" castshadow="true"/>')
    a('    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="1"/>')
    a(f'    <body name="base" pos="0 0 {h0:.6g}">')
    a('      <freejoint name="root"/>')
    a('      ' + inertial("body"))
    a('      <camera name="track" mode="trackcom" pos="0.75 -0.75 0.35" xyaxes="0.707 0.707 0 -0.25 0.25 0.935"/>')
    a(f'      <geom class="collision" name="body_box" type="box" pos="{v((blo + bhi) / 2)}" size="{v((bhi - blo) / 2)}"/>')
    imu, = [i for i in P["instances"] if i["part"] == "imu"]
    a(f'      <site name="imu" pos="{v(np.asarray(imu["pos_mm"]) / 1000.0)}" size="0.006" rgba="1 0.6 0 1"/>')
    a(visuals("body", "      "))
    for c in CORNERS:
        p = pts[c]
        a(f'      <body name="{c}_thigh" pos="{v(p["hip_axis"])}">')
        a('        ' + inertial(f"{c}_thigh"))
        a(f'        <joint name="{c}_hip" class="servo" range="{math.radians(rng["hip"][0]):.5f} {math.radians(rng["hip"][1]):.5f}"/>')
        yt = ymid(f"{c}_thigh", "lf_thigh") - p["hip_axis"][1]
        kn = p["knee_pin"] - p["hip_axis"]
        a(f'        <geom class="collision" name="{c}_thigh_cap" type="capsule" size="0.012" '
          f'fromto="0 {yt:.5f} 0 {kn[0]:.5f} {yt:.5f} {kn[2]:.5f}"/>')
        a(visuals(f"{c}_thigh", "        "))
        a(f'        <body name="{c}_shin" pos="{v(kn)}">')
        a('          ' + inertial(f"{c}_shin"))
        a(f'          <joint name="{c}_knee" class="passive" range="{math.radians(rng["knee"][0]):.5f} {math.radians(rng["knee"][1]):.5f}"/>')
        ys = ymid(f"{c}_shin", "lf_shin") - p["knee_pin"][1]
        ft = p["foot_centre"] - p["knee_pin"]
        a(f'          <geom class="collision" name="{c}_shin_cap" type="capsule" size="0.010" '
          f'fromto="0 {ys:.5f} 0 {ft[0] * 0.8:.5f} {ys:.5f} {ft[2] * 0.8:.5f}"/>')
        a(f'          <geom class="collision" name="{c}_foot" type="sphere" size="0.025" pos="{v(ft)}" condim="3"/>')
        a(f'          <site name="{c}_foot" pos="{v(ft)}" size="0.004"/>')
        a(visuals(f"{c}_shin", "          "))
        a('        </body>')
        a('      </body>')
        a(f'      <body name="{c}_crank" pos="{v(p["knee_servo_axis"])}">')
        a('        ' + inertial(f"{c}_crank"))
        a(f'        <joint name="{c}_knee_servo" class="servo" range="{math.radians(rng["crank"][0]):.5f} {math.radians(rng["crank"][1]):.5f}"/>')
        a(visuals(f"{c}_crank", "        "))
        a(f'        <body name="{c}_rod" pos="{v(p["crank_pin"] - p["knee_servo_axis"])}">')
        a('          ' + inertial(f"{c}_rod"))
        a(f'          <joint name="{c}_rod_top" class="passive"/>')
        a(f'          <site name="{c}_rod_bottom" pos="{v(p["shin_lever_pin"] - p["crank_pin"])}" size="0.003"/>')
        a(visuals(f"{c}_rod", "          "))
        a('        </body>')
        a('      </body>')
    a('    </body>')
    a('  </worldbody>')

    a('  <equality>')
    for c in CORNERS:
        p = pts[c]
        a(f'    <connect name="{c}_push_rod" body1="{c}_rod" body2="{c}_shin" anchor="{v(p["shin_lever_pin"] - p["crank_pin"])}" '
          f'solref="{LOOP_SOLREF}" solimp="{LOOP_SOLIMP}"/>')
    a('  </equality>')

    a('  <actuator>')
    for c in CORNERS:
        for j in ("hip", "knee_servo"):
            lo, hi = rng["hip"] if j == "hip" else rng["crank"]
            a(f'    <position name="{c}_{j}" joint="{c}_{j}" class="servo" ctrlrange="{math.radians(lo):.5f} {math.radians(hi):.5f}"/>')
    a('  </actuator>')

    a('  <sensor>')
    a('    <framequat name="imu_quat" objtype="site" objname="imu"/>')
    a('    <gyro name="imu_gyro" site="imu"/>')
    a('    <accelerometer name="imu_acc" site="imu"/>')
    for c in CORNERS:
        for j in ("hip", "knee_servo"):
            a(f'    <jointpos name="{c}_{j}_pos" joint="{c}_{j}"/>')
    for c in CORNERS:
        for j in ("hip", "knee_servo"):
            a(f'    <jointvel name="{c}_{j}_vel" joint="{c}_{j}"/>')
    for c in CORNERS:
        for j in ("hip", "knee_servo"):
            a(f'    <actuatorfrc name="{c}_{j}_torque" actuator="{c}_{j}"/>')
    a('  </sensor>')
    a('</mujoco>')
    open(os.path.join(D, "beebop.xml"), "w").write("\n".join(x for x in xml if x) + "\n")
    print("wrote", os.path.join(D, "beebop.xml"))


if __name__ == "__main__":
    main()
