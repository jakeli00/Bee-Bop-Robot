"""Link mass, centre of mass and inertia from parts.json + masses.csv + meshes (run by make_xml.py)."""
import csv, json, os, struct
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))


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


def main():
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
    json.dump(dict(total_mass_kg=round(total, 4), frame=P["frame"], links=out), open(os.path.join(D, "links.json"), "w"),
              indent=1)
    print(f"total {total * 1000:.0f} g")
    for name, v in out.items():
        print(f"  {name:10s} {v['mass_kg'] * 1000:8.1f} g   com {np.round(np.asarray(v['com_m']) * 1000, 1)} mm   "
              f"{len(v['parts'])} parts")


if __name__ == "__main__":
    main()
