"""Build simulator roads from real OpenStreetMap data (cached by data/osm_fetch.py).
Road data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).

For each road:
 1. stitch the OSM ways into one continuous route (longest geodesic path through the way graph; on dual carriageways
    one carriageway is taken), project lat/lon to local metres;
 2. smooth the polyline along the road (Gaussian, 12 m) and compute the REAL curvature;
 3. choose the stretch and a single uniform geometric scale so that it fits the 9 m arena, stays within the robot's
    turning limit (|kappa_sim| <= 2.3 1/m) and never comes within 1 m (sim) of itself -> the longest such stretch;
 4. speed-limit signs where the mapped maxspeed changes (and at the start); values not available as a YOLO class are
    ROUNDED DOWN to the nearest 10 km/h; missing tags are DEFAULTED by road class and country and marked as such;
    traffic signals from OSM nodes on the route (stop line 1.5 m sim before each, as in the random worlds).
Speeds keep the Pi's mapping (120 km/h -> 1 m/s). Lateral dynamics are therefore NOT similar to the real road unless
s_v^2 / s_L happens to match; the report states the ratio.

    python data/osm_roads.py            # builds data/osm/<key>.json for all cached roads + results/osm/*.png
"""
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import networkx as nx
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree

import config as C
from sim.track import Track
from sim.world import RoadObject, World

RAW = os.path.join(ROOT, "data", "osm", "raw")
OUT = os.path.join(ROOT, "data", "osm")
FIG = os.path.join(ROOT, "results", "osm")
SMOOTH_ALONG_M = 12.0    # Gaussian smoothing along the road (m); 8/12/15/20 compared: 12 = least node-spike curvature
                         # artefact for <= 1.5 m mean deviation from the OSM nodes
KAPPA_SIM_MAX = C.TRACK_KAPPA_MAX - 0.1   # stay a little inside TRACK_KAPPA_MAX (two-lane: inner lane radius)
FIT = 8.6                # m, the stretch's bounding box must fit in this
MIN_GAP_SIM = 1.2        # m between placed objects
OSM_LANE_W = 0.4         # m per lane in the sim (not to scale)
FIRST_SIGN_S = 2.5       # m (sim): the opening limit sign stands this far in, so the robot sees it before passing it
ATTRIBUTION = "Road geometry and tags (c) OpenStreetMap contributors, ODbL 1.0"
COUNTRY = {"thamarassery_ghat": "IN", "b500_black_forest": "DE"}
# defaults used ONLY where a way has no maxspeed tag (marked DEFAULTED); rural defaults
DEFAULT_LIMIT = {"DE": {"motorway": 120, "trunk": 100, "primary": 100, "secondary": 100, "tertiary": 100},
                 "IN": {"motorway": 120, "trunk": 80, "primary": 70, "secondary": 60, "tertiary": 50}}


def parse_maxspeed(tag, highway, country):
    """-> (class value 10..120, provenance string)."""
    if tag is None:
        v = DEFAULT_LIMIT[country].get(highway, 50)
        return v, f"DEFAULTED (no maxspeed tag; highway={highway}, {country} rural default {v} km/h)"
    m = re.match(r"\s*(\d+)\s*(mph)?", str(tag))
    if not m:
        v = DEFAULT_LIMIT[country].get(highway, 50)
        return v, f"DEFAULTED (unparsed maxspeed '{tag}'; {country} default {v})"
    kmh = float(m.group(1)) * (1.609344 if m.group(2) else 1.0)
    v = int(min(C.X_MAX, max(10, math.floor(kmh / 10 + 1e-9) * 10)))
    return v, (f"OSM maxspeed={tag}" if abs(kmh - v) < 1e-6 else f"OSM maxspeed={tag} -> ROUNDED DOWN to {v} (YOLO classes are multiples of 10)")


def build_route(data):
    ways = [e for e in data["elements"] if e["type"] == "way" and "geometry" in e]
    G = nx.Graph()
    key = lambda p: (round(p["lat"], 7), round(p["lon"], 7))
    lat0 = np.mean([p["lat"] for w in ways for p in w["geometry"]])
    for w in ways:
        g = w["geometry"]
        for a, b in zip(g[:-1], g[1:]):
            ka, kb = key(a), key(b)
            d = math.hypot((b["lat"] - a["lat"]) * 111320, (b["lon"] - a["lon"]) * 111320 * math.cos(math.radians(lat0)))
            if ka != kb:
                G.add_edge(ka, kb, length=d, way=w["id"], tags=w.get("tags", {}))
    comp = max(nx.connected_components(G), key=len)
    H = G.subgraph(comp)
    a = next(iter(comp))
    far = lambda src: max(nx.single_source_dijkstra_path_length(H, src, weight="length").items(), key=lambda kv: kv[1])[0]
    A = far(a)
    B = far(A)
    path = nx.dijkstra_path(H, A, B, weight="length")
    ll = np.array(path)
    xy = np.c_[(ll[:, 1] - ll[:, 1].mean()) * 111320 * math.cos(math.radians(lat0)), (ll[:, 0] - ll[:, 0].mean()) * 111320]
    edges = [H.edges[u, v] for u, v in zip(path[:-1], path[1:])]
    signals = [e for e in data["elements"] if e["type"] == "node" and e.get("tags", {}).get("highway") == "traffic_signals"]
    sig_xy = np.array([[(n["lon"] - ll[:, 1].mean()) * 111320 * math.cos(math.radians(lat0)),
                        (n["lat"] - ll[:, 0].mean()) * 111320] for n in signals]).reshape(-1, 2)
    proj = dict(lat_cos=float(lat0), lat_origin=float(ll[:, 0].mean()), lon_origin=float(ll[:, 1].mean()))
    return xy, edges, sig_xy, ll, proj


def smooth(xy, edges):
    """Resample the route at 1 m and smooth it with a Gaussian of SMOOTH_ALONG_M along the road; curvature from central
    differences of the smoothed line (uniform resolution: features longer than ~2.5 sigma survive)."""
    from scipy.ndimage import gaussian_filter1d
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s_nodes = np.r_[0.0, np.cumsum(seg)]
    s = np.arange(0, s_nodes[-1], 1.0)
    pts = np.c_[np.interp(s, s_nodes, xy[:, 0]), np.interp(s, s_nodes, xy[:, 1])]
    edge_of = np.clip(np.searchsorted(s_nodes, s, side="right") - 1, 0, len(edges) - 1)
    P = np.c_[gaussian_filter1d(pts[:, 0], SMOOTH_ALONG_M, mode="nearest"), gaussian_filter1d(pts[:, 1], SMOOTH_ALONG_M, mode="nearest")]
    d1, d2 = np.gradient(P, axis=0), np.gradient(np.gradient(P, axis=0), axis=0)
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1), 1e-9) ** 3
    sd = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    dev = cKDTree(P).query(xy)[0]
    return dict(P=P, kappa=kappa, s=sd, edge_of=edge_of, dev_mean=float(dev.mean()), dev_max=float(dev.max()))


def window_ok(P, kappa, i0, i1):
    w = P[i0:i1]
    ext = (w.max(0) - w.min(0)).max()
    scale = FIT / ext
    if np.abs(kappa[i0:i1]).max() / scale > KAPPA_SIM_MAX:
        return None
    sub = w[::3]
    pairs = cKDTree(sub).query_pairs(C.TRACK_MIN_SEP / scale, output_type="ndarray")
    if len(pairs) and np.any(np.abs(pairs[:, 0] - pairs[:, 1]) * 3 > 3.0 / scale):
        return None
    return scale


def choose_window(sm, edges, country, sig_xy, min_real_m=(1200, 800, 500)):
    """Longest real stretch (weighted by the fraction of samples with a TAGGED maxspeed, + a bonus per real traffic
    signal) that fits the arena at a scale keeping |kappa_sim| <= KAPPA_SIM_MAX with no self-approach < 1 m (sim)."""
    P, kappa = sm["P"], sm["kappa"]
    n = len(P)
    tagged = np.array([edges[e]["tags"].get("maxspeed") is not None for e in sm["edge_of"]], float)
    sig_idx = cKDTree(P).query(sig_xy)[1] if len(sig_xy) else np.array([], int)
    for min_len in min_real_m:
        best = None
        for i0 in range(0, n - min_len, 25):
            lo, hi = min_len - 1, n - i0
            if window_ok(P, kappa, i0, i0 + min_len) is None:
                continue
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if window_ok(P, kappa, i0, i0 + mid) is not None:
                    lo = mid
                else:
                    hi = mid - 1
            i1 = i0 + lo
            scale = window_ok(P, kappa, i0, i1)
            n_sig = int(np.sum((sig_idx >= i0) & (sig_idx < i1)))
            score = lo * tagged[i0:i1].mean() + 400 * n_sig
            if best is None or score > best[0]:
                best = (score, i0, i1, scale, lo * scale, n_sig)
        if best is not None:
            return best[1:]
    raise RuntimeError("no stretch satisfies the arena / curvature / separation constraints")


def limit_segments(vals, whys, min_len):
    """Run-length segments of the parsed limit along the stretch; segments shorter than min_len samples are merged
    into the neighbour with the LOWER limit (conservative). Returns [(start_idx, value, provenance)]."""
    segs = []
    for i, (v, w) in enumerate(zip(vals, whys)):
        if not segs or v != segs[-1][1]:
            segs.append([i, v, w, 1])
        else:
            segs[-1][3] += 1
    changed = True
    while changed and len(segs) > 1:
        changed = False
        k = min(range(len(segs)), key=lambda j: segs[j][3])
        if segs[k][3] >= min_len:
            break
        nb = [j for j in (k - 1, k + 1) if 0 <= j < len(segs)]
        j = min(nb, key=lambda q: segs[q][1])
        lo, hi = sorted((j, k))
        keep = segs[j] if segs[j][1] <= segs[k][1] else segs[k]
        merged = [segs[lo][0], keep[1], keep[2] + f" [MERGED a {segs[k][3]} m zone of {segs[k][1]} km/h, kept the lower limit]"
                  if keep is segs[j] else keep[2] + f" [MERGED, absorbed a {segs[j][3]} m zone of {segs[j][1]} km/h]",
                  segs[lo][3] + segs[hi][3]]
        segs[lo:hi + 1] = [merged]
        merged_again = []
        for sg in segs:                      # re-merge equal neighbours
            if merged_again and merged_again[-1][1] == sg[1]:
                merged_again[-1][3] += sg[3]
            else:
                merged_again.append(sg)
        segs = merged_again
        changed = True
    return [(sg[0], sg[1], sg[2]) for sg in segs]


def build(key):
    data = json.load(open(os.path.join(RAW, f"{key}.json")))
    country = COUNTRY[key]
    xy, edges, sig_xy, ll, proj = build_route(data)
    sm = smooth(xy, edges)
    i0, i1, scale, sim_len, n_sig = choose_window(sm, edges, country, sig_xy)
    P = sm["P"][i0:i1]
    c = (P.max(0) + P.min(0)) / 2
    xy_sim = (P - c) * scale + C.ARENA / 2
    seed = 9000 + sum(map(ord, key))
    surf = np.array([0 if edges[e]["tags"].get("surface", "asphalt") in ("asphalt", "paved", "concrete") else 1
                     for e in sm["edge_of"][i0:i1]], np.int8)
    tr = Track.from_centerline(xy_sim, seed, key, width=OSM_LANE_W)
    # per-sample tags along the sim track
    s_real = np.arange(i0, i1) - i0                       # 1 m real per sample
    s_sim_of = lambda sr: sr * tr.length / max(s_real[-1], 1)
    if surf.max() > 0:
        tr.surface = np.interp(np.linspace(0, len(surf) - 1, tr.N), np.arange(len(surf)), surf).round().astype(np.int8)
    world = World.from_objects(tr, [], seed=seed)
    rng = np.random.default_rng([seed, 3])
    objs, dropped, prov = [], [], []
    taken = []

    def free(s):
        return s > 0.3 and s < tr.length - 1.2 and all(abs(s - t) >= MIN_GAP_SIM for t in taken)

    # speed signs at the start and wherever the (parsed, short-zone-merged) limit changes
    parsed = [parse_maxspeed(edges[e]["tags"].get("maxspeed"), edges[e]["tags"].get("highway"), country)
              for e in sm["edge_of"][i0:i1]]
    min_zone = int(math.ceil((MIN_GAP_SIM + 0.2) / scale))      # real metres that become >= 1.4 m in the sim
    for j, v, why in limit_segments([p[0] for p in parsed], [p[1] for p in parsed], min_zone):
        e = sm["edge_of"][i0 + j]
        s = max(FIRST_SIGN_S, s_sim_of(j))   # the camera cannot see a sign closer than ~0.7 m: the first one must be ahead
        rec = dict(kind="speed", value=v, s_sim=round(float(s), 2), s_real_m=int(j), osm_way=int(edges[e]["way"]),
                   provenance=why, defaulted=why.startswith("DEFAULTED"), rounded="ROUNDED" in why, merged="MERGED" in why)
        if free(s):
            o = world.make_object("speed", s, value=v, reason=why)
            objs.append(o), taken.append(o.s), prov.append(rec)
        else:
            dropped.append(dict(rec, dropped="closer than 1.2 m (sim) to another object"))
    # traffic signals snapped to the stretch
    if len(sig_xy):
        tree = cKDTree(P)
        for q in sig_xy:
            d, j = tree.query(q)
            if d > 15:
                continue
            s = s_sim_of(j)
            if s - World.LIGHT_BEYOND_LINE < 0.3:
                continue
            if free(s) and free(s - World.LIGHT_BEYOND_LINE + 0.61):
                o = world.make_object("light", s, s_line=float(s - World.LIGHT_BEYOND_LINE),
                                      light_period=C.LIGHT_RED_S + C.LIGHT_GREEN_S,
                                      light_phase=float(rng.uniform(0, 15)), reason="OSM highway=traffic_signals")
                objs.append(o), taken.append(o.s)
                prov.append(dict(kind="light", s_sim=round(float(s), 2), s_real_m=int(j), provenance="OSM highway=traffic_signals"))
    world = World.from_objects(tr, objs, seed=seed)
    kap_sim = tr.kappa
    s_v = C.ALPHA_SCALE / (1 / 3.6)                      # sim m/s per real m/s (1 m/s per 120 km/h)
    meta = dict(key=key, description=data["_meta"]["description"], attribution=ATTRIBUTION, fetched=data["_meta"]["fetched"],
                query=data["_meta"]["query"], country=country, route_length_real_m=float(sm["s"][-1]),
                window_real_m=[int(i0), int(i1)], window_length_real_m=int(i1 - i0), scale=f"1:{1 / scale:.0f}",
                scale_factor=float(scale), sim_length_m=float(tr.length), kappa_real_max=float(np.abs(sm["kappa"][i0:i1]).max()),
                kappa_sim_max=float(np.abs(kap_sim).max()), min_radius_real_m=float(1 / np.abs(sm["kappa"][i0:i1]).max()),
                smoothing_along_m=SMOOTH_ALONG_M, osm_node_deviation_mean_m=sm["dev_mean"], osm_node_deviation_max_m=sm["dev_max"],
                speed_scale="1 m/s sim per 120 km/h real (the Pi's mapping)", lateral_accel_ratio_sim_over_real=float(s_v ** 2 / scale),
                projection=proj, center_m=[float(c[0]), float(c[1])],
                width_sim_m=OSM_LANE_W, width_note="two 0.4 m lanes, left-hand traffic; not to scale",
                surface_note="from OSM surface tags (asphalt -> smooth)", objects=prov, dropped=dropped,
                n_defaulted=int(sum(p.get("defaulted", False) for p in prov)), n_rounded=int(sum(p.get("rounded", False) for p in prov)),
                n_merged=int(sum(p.get("merged", False) for p in prov)), tagged_fraction=float(np.mean([parse_maxspeed(edges[e]['tags'].get('maxspeed'), None, country)[1].startswith('OSM') for e in sm['edge_of'][i0:i1]])))
    tr.meta = meta
    json.dump(dict(meta=meta, xy_sim=np.round(tr.xy[::5], 5).tolist(), seed=seed,
                   objects=[dict(kind=o.kind, s=o.s, value=o.value, s_line=o.s_line, light_phase=o.light_phase,
                                 light_period=o.light_period, reason=o.reason) for o in world.objects]),
              open(os.path.join(OUT, f"{key}.json"), "w"), indent=1)
    figure(key, xy, sm, i0, i1, tr, world, meta, sig_xy)
    return tr, world, meta


def figure(key, xy, sm, i0, i1, tr, world, meta, sig_xy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    ink, ink2 = "#191919", "#666666"
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], hspace=0.35, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(xy[:, 0] / 1000, xy[:, 1] / 1000, color="#bbbbbb", lw=1, label="whole OSM route (stitched ways)")
    P = sm["P"]
    ax.plot(P[i0:i1, 0] / 1000, P[i0:i1, 1] / 1000, color="#257de0", lw=2.5, label=f"stretch used ({(i1 - i0) / 1000:.2f} km)")
    if len(sig_xy):
        ax.plot(sig_xy[:, 0] / 1000, sig_xy[:, 1] / 1000, "s", ms=4, color=ink, label="OSM traffic signals")
    ax.set_aspect("equal"), ax.set_xlabel("km east"), ax.set_ylabel("km north"), ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"{meta['description']}\nreal geometry (projected)", loc="left", fontsize=9, color=ink)
    fig.text(0.01, 0.005, ATTRIBUTION, fontsize=8, color=ink2)
    ax = fig.add_subplot(gs[0, 1])
    left, right = tr.edges()
    ax.fill(np.r_[left[:, 0], right[::-1, 0]], np.r_[left[:, 1], right[::-1, 1]], color="#d4d4d4", lw=0)
    ax.plot(tr.xy[:, 0], tr.xy[:, 1], color="#c8a400", lw=0.8, ls="--")
    for o in world.objects:
        x, y = o.pos
        if o.kind == "speed":
            star = ("*" if "DEFAULTED" in o.reason else "") + ("~" if "ROUNDED" in o.reason else "") + ("m" if "MERGED" in o.reason else "")
            ax.plot(x, y, "o", ms=13, mfc="white", mec="#dc3c3d", mew=1.8)
            ax.text(x, y, f"{o.value}{star}", ha="center", va="center", fontsize=6.5)
        else:
            ax.plot(x, y, "s", ms=10, mfc=ink, mec="white")
    p0, p1 = tr.point(0.0), tr.point(tr.length)
    ax.annotate("start", p0, fontsize=8, color=ink2), ax.annotate("end", p1, fontsize=8, color=ink2)
    ax.set_xlim(0, C.ARENA), ax.set_ylim(0, C.ARENA), ax.set_aspect("equal")
    ax.set_title(f"in the simulator: scale {meta['scale']}, {tr.length:.1f} m of road\n* = DEFAULTED limit, "
                 f"~ = rounded down to a YOLO class, m = short zone merged (lower kept)", loc="left", fontsize=9, color=ink)
    ax = fig.add_subplot(gs[1, :])
    sr = np.arange(i1 - i0)
    ax.plot(sr, sm["kappa"][i0:i1], color="#257de0", lw=1.2, label="real curvature κ (1/m), from the smoothed OSM geometry")
    ax.set_xlabel("distance along the real road (m)"), ax.set_ylabel("κ real (1/m)")
    for o in world.objects:
        ax.axvline(o.s / tr.length * (i1 - i0), color=ink2, lw=0.6, ls=":")
    ax.set_title(f"min real radius {meta['min_radius_real_m']:.0f} m  ->  max |κ| in the sim {meta['kappa_sim_max']:.2f} 1/m; "
                 f"OSM node deviation from the smoothed line: mean {meta['osm_node_deviation_mean_m']:.1f} m, "
                 f"max {meta['osm_node_deviation_max_m']:.1f} m", loc="left", fontsize=9, color=ink)
    ax.spines["top"].set_visible(False), ax.spines["right"].set_visible(False)
    fig.savefig(os.path.join(FIG, f"{key}.png"), bbox_inches="tight", dpi=100)
    plt.close(fig)


def load_road(key):
    """(track, world) for a built OSM road (data/osm/<key>.json)."""
    d = json.load(open(os.path.join(OUT, f"{key}.json")))
    tr = Track.from_centerline(np.array(d["xy_sim"]), d["seed"], key, width=OSM_LANE_W, meta=d["meta"])
    world = World.from_objects(tr, [], seed=d["seed"])
    objs = []
    for o in d["objects"]:
        kw = dict(reason=o["reason"])
        if o["kind"] == "speed":
            kw["value"] = o["value"]
        else:
            kw.update(s_line=o["s_line"], light_phase=o["light_phase"], light_period=o["light_period"])
        objs.append(world.make_object(o["kind"], o["s"], **kw))
    return tr, World.from_objects(tr, objs, seed=d["seed"])


def main():
    for f in sorted(os.listdir(RAW)):
        key = f[:-5]
        tr, world, m = build(key)
        print(f"{key}: route {m['route_length_real_m'] / 1000:.1f} km; stretch {m['window_length_real_m']} m at {m['scale']} -> "
              f"{m['sim_length_m']:.1f} m sim; min real radius {m['min_radius_real_m']:.0f} m (sim max |k| {m['kappa_sim_max']:.2f}); "
              f"signs {sum(o.kind == 'speed' for o in world.objects)} (defaulted {m['n_defaulted']}, rounded {m['n_rounded']}), "
              f"lights {sum(o.kind == 'light' for o in world.objects)}, dropped {len(m['dropped'])}; "
              f"OSM dev mean {m['osm_node_deviation_mean_m']:.1f} m; lateral-accel ratio sim/real {m['lateral_accel_ratio_sim_over_real']:.2f}")
        for p in m["objects"]:
            print(f"     {p['kind']:5s} s_sim {p['s_sim']:5.2f}  {p.get('value', '')}  {p['provenance']}")


if __name__ == "__main__":
    main()
