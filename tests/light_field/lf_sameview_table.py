#!/usr/bin/env python3
"""
lf_sameview_table.py -- precompute same-view spatial-reuse neighbour tables for the
Looking Glass Go panel (1440 x 2560, 66 views), for an arbitrary reuse ellipse.

Algorithm 1 (precompute).
  The view index of panel subpixel (n, y) is  u = floor(N * frac((n + beta*y - K) / L)).
  Which subpixel offsets (dn, dy) around a target land in the target's own view depends on
  nothing but the target's residue r0 in [0, w) inside its view bin (w = L/N columns):

      offset valid  <=>  (zeta + r0) mod L < w,      zeta = (dn + beta*dy) mod L.

  As r0 sweeps [0, w) each offset switches at most once, so every offset in the ellipse
  falls in one of three classes:
      A:  zeta <  w          valid iff r0 <  tau,  tau = w - zeta
      B:  zeta >  L - w      valid iff r0 >= tau,  tau = L - zeta
      -:  otherwise          never the same view, dropped from the table
  Store A sorted by tau descending and B sorted by tau ascending. For any r0 the valid set
  is a prefix of A (the entries with tau > r0) and a prefix of B (tau <= r0). One table
  serves every target of every view; only panel clipping is position dependent.

  Everything is exact integer arithmetic in "ticks": 1 column = 66,000,000 ticks, so
  L = 1,217,634,000, w = 18,449,000, beta = 29,771,082 and K = 362,181,600 are all integers.
  The runtime residue is computed in int32 (see LF_SV_Residue in lf_sameview_sample.hlsl);
  this file emulates the same operations and asserts that no intermediate leaves int32.

Algorithm 2 (runtime, mirrored here for validation): residue r0 -> two prefix counts
  a = #{A: tau > r0}, b = #{B: tau <= r0} by binary search -> uniform index in [0, a+b)
  -> offset -> clip to panel.  Stratified variant: the table is split into S angular
  sectors, each with its own A/B lists; one draw per sector gives S distinct, well-spread
  neighbours with no rejection and no duplicates.

Usage:
  python3 lf_sameview_table.py --tile-radius 10 --strata 6 --out lf_sameview_R10
  python3 lf_sameview_table.py --rx 38.7 --ry 37.5 --validate 400 --plot fig.png
"""
import argparse, json, math, sys, time
import numpy as np

# ----------------------------------------------------------------------------- calibration
N = 66
WS, H = 4320, 2560                       # subpixel columns, rows
L_U, B_U, K_U = 18_449_000, 451_077, 5_487_600     # micro-columns (exact)
TPC = 66_000_000                         # ticks per column
L_T, W_T, B_T, K_T = 66 * L_U, L_U, 66 * B_U, 66 * K_U
TILE_W, TILE_H = 372, 682
PX_PER_TILE_X, PX_PER_TILE_Y = (WS / 3) / TILE_W, H / TILE_H   # 3.871, 3.754
INT32_MAX = 2**31 - 1


def residue(n, y):
    """Exact (view, residue in ticks) of subpixel column n, row y -- the int32 recipe used
    by the shader.  Vectorised over numpy int64 arrays; asserts int32 safety."""
    n = np.asarray(n, dtype=np.int64); y = np.asarray(y, dtype=np.int64)
    a = (1000 * n) % 18449                       # 1e6*n mod L_U == 1000*((1000 n) mod 18449)
    pm = (1000 * a + B_U * y - K_U) % L_U        # python/numpy % is non-negative
    t = 66 * pm                                  # ticks inside the lens period
    assert (1000 * a + B_U * y).max() <= INT32_MAX and t.max() <= INT32_MAX
    view = t // L_U                              # bin width in ticks == L_U
    return view, t - view * L_U


def view_float64(n, y):
    """The calibration as the display shader states it (double precision), for cross-checks."""
    n = np.asarray(n, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    a = (n + 0.451077 * y - 5.4876) / 18.449
    return np.floor(66.0 * (a - np.floor(a))).astype(np.int64)


# ----------------------------------------------------------------------------- Algorithm 1
def build_table(rx, ry, strata=6, shape="ellipse"):
    """Returns dict with packed entries and per-stratum ranges.
    rx, ry: reuse radii in panel pixels (horizontal distance measured as dn/3)."""
    mx, my = int(math.floor(3 * rx)), int(math.floor(ry))
    dn, dy = np.meshgrid(np.arange(-mx, mx + 1), np.arange(-my, my + 1), indexing="ij")
    dn = dn.ravel().astype(np.int64); dy = dy.ravel().astype(np.int64)
    if shape == "ellipse":
        inside = (dn / 3.0 / rx) ** 2 + (dy / ry) ** 2 <= 1.0
    else:
        inside = (np.abs(dn) <= 3 * rx) & (np.abs(dy) <= ry)
    inside &= ~((dn == 0) & (dy == 0))
    dn, dy = dn[inside], dy[inside]
    n_window = int(dn.size)

    zeta = (TPC * dn + B_T * dy) % L_T                       # exact, int64
    isA = zeta < W_T
    isB = (L_T - zeta) < W_T
    tau = np.where(isA, W_T - zeta, L_T - zeta)              # A: r < tau ; B: r >= tau
    keep = isA | isB
    dn, dy, tau, isA = dn[keep], dy[keep], tau[keep], isA[keep]

    # strata: angular sectors in normalised ellipse coordinates
    theta = np.arctan2(dy / ry, (dn / 3.0) / rx)
    sector = np.floor(strata * (theta + math.pi) / (2 * math.pi)).astype(np.int64) % strata

    entries, ranges = [], []        # ranges[s] = (offA, nA, offB, nB); ranges[-1] = global
    def push(mask):
        offA = len(entries)
        idx = np.where(mask & isA)[0]; idx = idx[np.argsort(-tau[idx], kind="stable")]
        entries.extend(zip(dn[idx], dy[idx], tau[idx]))
        offB = len(entries)
        idx = np.where(mask & ~isA)[0]; idx = idx[np.argsort(tau[idx], kind="stable")]
        entries.extend(zip(dn[idx], dy[idx], tau[idx]))
        ranges.append((offA, offB - offA, offB, len(entries) - offB))
    for s in range(strata):
        push(sector == s)
    push(np.ones_like(isA, dtype=bool))                      # global lists last

    e = np.array(entries, dtype=np.int64).reshape(-1, 3)
    packed = ((e[:, 1] & 0xFFFF) << 16) | (e[:, 0] & 0xFFFF)  # dy<<16 | dn, two's complement
    return dict(rx=rx, ry=ry, shape=shape, strata=strata, n_window=n_window,
                dn=e[:, 0], dy=e[:, 1], tau=e[:, 2], packed=packed.astype(np.uint32),
                ranges=np.array(ranges, dtype=np.int64))


# ----------------------------------------------------------------------------- Algorithm 2 (emulated)
def count_greater_desc(tau_desc, r):
    """#{tau > r} in a descending array, by the same loop the shader runs."""
    lo, length = 0, len(tau_desc)
    while length > 0:
        half = length >> 1; mid = lo + half
        if tau_desc[mid] > r: lo = mid + 1; length -= half + 1
        else: length = half
    return lo


def count_le_asc(tau_asc, r):
    lo, length = 0, len(tau_asc)
    while length > 0:
        half = length >> 1; mid = lo + half
        if tau_asc[mid] <= r: lo = mid + 1; length -= half + 1
        else: length = half
    return lo


def valid_range(T, s, r):
    """(a, b, offA, offB) for stratum s (or -1 global) at residue r."""
    offA, nA, offB, nB = T["ranges"][s]
    a = count_greater_desc(T["tau"][offA:offA + nA], r)
    b = count_le_asc(T["tau"][offB:offB + nB], r)
    return a, b, offA, offB


def draw(T, s, r, xi):
    a, b, offA, offB = valid_range(T, s, r)
    c = a + b
    if c == 0: return None
    i = min(int(xi * c), c - 1)
    j = offA + i if i < a else offB + (i - a)
    return int(T["dn"][j]), int(T["dy"][j])


def valid_set(T, s, r):
    a, b, offA, offB = valid_range(T, s, r)
    idx = np.r_[offA:offA + a, offB:offB + b]
    return set(zip(T["dn"][idx].tolist(), T["dy"][idx].tolist()))


# ----------------------------------------------------------------------------- validation
def brute_force(T, n0, y0):
    """All same-view subpixels of (n0, y0) inside the ellipse, by direct view evaluation."""
    rx, ry = T["rx"], T["ry"]
    mx, my = int(math.floor(3 * rx)), int(math.floor(ry))
    n = np.arange(max(0, n0 - mx), min(WS - 1, n0 + mx) + 1)
    y = np.arange(max(0, y0 - my), min(H - 1, y0 + my) + 1)
    nn, yy = np.meshgrid(n, y, indexing="ij"); nn = nn.ravel(); yy = yy.ravel()
    dn, dy = nn - n0, yy - y0
    if T["shape"] == "ellipse":
        inside = (dn / 3.0 / rx) ** 2 + (dy / ry) ** 2 <= 1.0
    else:
        inside = np.ones_like(dn, dtype=bool)
    inside &= ~((dn == 0) & (dy == 0))
    u0 = residue(np.array([n0]), np.array([y0]))[0][0]
    v, _ = residue(nn[inside], yy[inside])
    same = v == u0
    vf = view_float64(nn[inside], yy[inside])
    return set(zip(dn[inside][same].tolist(), dy[inside][same].tolist())), int((vf != v).sum()), int(inside.sum())


def validate(T, n_targets, seed=0, n_draws=200_000, n_uniform_targets=4):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    # targets: interior plus a share at the panel borders
    n0 = rng.integers(0, WS, n_targets); y0 = rng.integers(0, H, n_targets)
    edge = rng.random(n_targets) < 0.15
    n0[edge] = rng.choice([0, 1, 2, WS - 3, WS - 2, WS - 1], edge.sum())
    y0[edge] = rng.choice([0, 1, H - 2, H - 1], edge.sum())
    mism = 0; float_dis = 0; counts = []; per_stratum_min = np.full(T["strata"], 10**9)
    for i in range(n_targets):
        u0, r = residue(np.array([n0[i]]), np.array([y0[i]])); r = int(r[0])
        bf, fd, _ = brute_force(T, int(n0[i]), int(y0[i]))
        tab = {(dn, dy) for dn, dy in valid_set(T, -1, r)
               if 0 <= n0[i] + dn < WS and 0 <= y0[i] + dy < H}
        if tab != bf: mism += 1
        float_dis += fd
        counts.append(len(valid_set(T, -1, r)))              # unclipped count
        strat_union = set()
        for s in range(T["strata"]):
            vs = valid_set(T, s, r); strat_union |= vs
            per_stratum_min[s] = min(per_stratum_min[s], len(vs))
        if strat_union != valid_set(T, -1, r): mism += 1
    # uniformity: chi-square over the valid entries for a few targets
    chi_p = []
    for i in range(n_uniform_targets):
        r = int(residue(np.array([n0[i]]), np.array([y0[i]]))[1][0])
        a, b, offA, offB = valid_range(T, -1, r); c = a + b
        xi = np.random.default_rng(seed * 1000 + 17 + i).random(n_draws)
        idx = np.minimum((xi * c).astype(np.int64), c - 1)
        obs = np.bincount(idx, minlength=c); exp = n_draws / c
        chi2 = float(((obs - exp) ** 2 / exp).sum()); df = c - 1
        try:
            from scipy.stats import chi2 as chi2_dist
            chi_p.append(float(chi2_dist.sf(chi2, df)))
        except Exception:                                      # normal approximation for large df
            z = (chi2 - df) / math.sqrt(2 * df)
            chi_p.append(0.5 * math.erfc(z / math.sqrt(2)))
    # count as a function of r0 across the whole bin
    rs = np.linspace(0, W_T - 1, 2000).astype(np.int64)
    sweep = np.array([sum(valid_range(T, -1, int(r))[:2]) for r in rs])
    # duplicate probability of K independent global draws (birthday) at the mean count
    K = T["strata"]; c = sweep.mean()
    p_dup = 1 - np.prod([(c - k) / c for k in range(K)])
    return dict(targets=n_targets, mismatched_targets=mism, float_vs_int_disagreements=float_dis,
                count_mean=float(np.mean(counts)), count_min=int(min(counts)), count_max=int(max(counts)),
                sweep_min=int(sweep.min()), sweep_max=int(sweep.max()),
                per_stratum_min=per_stratum_min.tolist(), chi2_p=[round(p, 3) for p in chi_p],
                p_duplicate_K_independent=float(p_dup), seconds=round(time.time() - t0, 1))


# ----------------------------------------------------------------------------- export
def export(T, stem, stats=None):
    np.savez(stem + ".npz", dn=T["dn"], dy=T["dy"], tau=T["tau"], packed=T["packed"],
             ranges=T["ranges"], rx=T["rx"], ry=T["ry"], strata=T["strata"])
    # raw binary: header + ranges + entries (uint32 pairs), see lf_sameview_sample.hlsl
    S = T["strata"]; nE = len(T["tau"])
    hdr = np.array([0x5653464C, 1, S, nE], dtype=np.uint32)          # 'LFSV', version, strata, entries
    rng_ = T["ranges"].astype(np.uint32).ravel()
    ent = np.stack([T["packed"], T["tau"].astype(np.uint32)], axis=1).ravel()
    with open(stem + ".bin", "wb") as f:
        f.write(hdr.tobytes()); f.write(rng_.tobytes()); f.write(ent.tobytes())
    meta = dict(rx=T["rx"], ry=T["ry"], shape=T["shape"], strata=S, entries=nE, window_offsets=T["n_window"],
                layout="header uint32[4]{magic,version,strata,entries}; ranges uint32[(strata+1)*4]{offA,nA,offB,nB} "
                       "(last = global); entries uint32[entries*2]{packed dy<<16|dn (int16 each), tau ticks}",
                ticks_per_column=TPC, L_ticks=L_T, w_ticks=W_T, stats=stats)
    with open(stem + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    # static-array header for small tables
    if nE <= 4096:
        with open(stem + ".hlsli", "w") as f:
            f.write(f"// generated by lf_sameview_table.py: rx={T['rx']:.3f} ry={T['ry']:.3f} px, {S} strata, {nE} entries\n")
            f.write(f"#define LF_SV_STRATA {S}\n#define LF_SV_ENTRIES {nE}\n")
            f.write("static const uint4 LF_SV_RANGES[LF_SV_STRATA + 1] = {\n")
            f.write(",\n".join(f"    uint4({a}, {b}, {c}, {d})" for a, b, c, d in T["ranges"].tolist()) + "\n};\n")
            f.write("static const uint2 LF_SV_TABLE[LF_SV_ENTRIES] = {\n")
            rows = [f"uint2(0x{p:08x}u, {t}u)" for p, t in zip(T["packed"].tolist(), T["tau"].tolist())]
            for i in range(0, nE, 4):
                f.write("    " + ", ".join(rows[i:i + 4]) + (",\n" if i + 4 < nE else "\n"))
            f.write("};\n")


# ----------------------------------------------------------------------------- figure
def plot(T, path, seed=3):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rng = np.random.default_rng(seed)
    offA, nA, offB, nB = T["ranges"][-1]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1.25]))
    # (a) the union pattern, coloured by family and threshold
    for off, n, cmap, lab in ((offA, nA, "Blues", "A: valid iff $r_0<\\tau$"), (offB, nB, "Oranges", "B: valid iff $r_0\\geq\\tau$")):
        sl = slice(off, off + n)
        sc = ax[0].scatter(T["dn"][sl] / 3.0, T["dy"][sl], c=T["tau"][sl] / W_T, cmap=cmap, vmin=0, vmax=1,
                           s=9, marker="s", label=lab)
    ax[0].add_patch(Rectangle((-1 / 6, -0.5), 1 / 3, 1, fill=False, ec="red", lw=1.5))
    ax[0].set_aspect("equal"); ax[0].invert_yaxis()
    ax[0].set_xlabel("$\\Delta n/3$ (panel pixel columns)"); ax[0].set_ylabel("$\\Delta y$ (rows)")
    ax[0].set_title(f"Union table, {nA + nB} offsets of {T['n_window']} in the ellipse\n"
                    f"colour = $\\tau/w$; each target sees a prefix of A and of B")
    ax[0].legend(loc="upper right", fontsize=8, markerscale=2)
    # (b) count vs r0
    rs = np.linspace(0, W_T - 1, 1500).astype(np.int64)
    a = np.array([valid_range(T, -1, int(r))[0] for r in rs]); b = np.array([valid_range(T, -1, int(r))[1] for r in rs])
    ax[1].plot(rs / W_T, a, color="tab:blue", label="prefix of A")
    ax[1].plot(rs / W_T, b, color="tab:orange", label="prefix of B")
    ax[1].plot(rs / W_T, a + b, color="k", lw=2, label="valid neighbours")
    ax[1].set_xlabel("target residue $r_0/w$ inside its view bin"); ax[1].set_ylabel("count")
    ax[1].set_title("Valid same-view neighbours vs residue\n(A shrinks, B grows, total nearly constant)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    # (c) one stratified draw for a random target
    n0, y0 = int(rng.integers(0, WS)), int(rng.integers(0, H))
    u0, r = residue(np.array([n0]), np.array([y0])); r = int(r[0])
    vs = valid_set(T, -1, r)
    pts = np.array(sorted(vs))
    rx, ry = T["rx"], T["ry"]
    theta = np.arctan2(pts[:, 1] / ry, (pts[:, 0] / 3.0) / rx)
    sec = np.floor(T["strata"] * (theta + math.pi) / (2 * math.pi)).astype(int) % T["strata"]
    ax[2].scatter(pts[:, 0] / 3.0, pts[:, 1], c=sec, cmap="tab10", vmin=0, vmax=9, s=9, marker="s")
    picks = [draw(T, s, r, rng.random()) for s in range(T["strata"])]
    for s, p in enumerate(picks):
        if p is not None:
            ax[2].scatter([p[0] / 3.0], [p[1]], s=140, facecolors="none", edgecolors="k", linewidths=2)
    ax[2].add_patch(Rectangle((-1 / 6, -0.5), 1 / 3, 1, fill=False, ec="red", lw=1.5))
    ax[2].set_aspect("equal"); ax[2].invert_yaxis()
    ax[2].set_xlabel("$\\Delta n/3$"); ax[2].set_ylabel("$\\Delta y$")
    ax[2].set_title(f"Target n={n0}, y={y0}: view {int(u0[0])}, $r_0/w$={r / W_T:.3f}\n"
                    f"{len(vs)} valid neighbours in {T['strata']} sectors; circles = one draw per sector")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rx", type=float, help="horizontal radius in panel pixels")
    ap.add_argument("--ry", type=float, help="vertical radius in panel pixels (default: rx)")
    ap.add_argument("--tile-radius", type=float, help="radius in quilt-tile pixels (372x682 tile); sets rx, ry")
    ap.add_argument("--shape", choices=["ellipse", "box"], default="ellipse")
    ap.add_argument("--strata", type=int, default=6, help="angular sectors (one draw each at runtime)")
    ap.add_argument("--validate", type=int, default=300, help="number of random targets for the brute-force check (0 = skip)")
    ap.add_argument("--out", help="output stem (.npz/.bin/.json[/.hlsli])")
    ap.add_argument("--plot", help="write a figure to this path")
    args = ap.parse_args()
    if args.tile_radius is not None:
        rx, ry = args.tile_radius * PX_PER_TILE_X, args.tile_radius * PX_PER_TILE_Y
    elif args.rx is not None:
        rx, ry = args.rx, (args.ry if args.ry is not None else args.rx)
    else:
        ap.error("give --rx [--ry] or --tile-radius")

    t0 = time.time()
    T = build_table(rx, ry, args.strata, args.shape)
    nE = len(T["tau"]); S = args.strata
    nU = int(T["ranges"][-1][1] + T["ranges"][-1][3])          # unique offsets (global lists)
    print(f"{args.shape} rx={rx:.2f} ry={ry:.2f} panel px: {T['n_window']} subpixel offsets in window, "
          f"{nU} can ever be same-view ({nU / T['n_window']:.3%} ~ 2/66); table {nE} entries incl. the global copy, "
          f"{nE * 8 / 1024:.1f} KB, built in {time.time() - t0:.2f}s")
    rg = T["ranges"]
    print("  per stratum (A,B):", ", ".join(f"({a},{b})" for _, a, _, b in rg[:-1].tolist()), f"| global ({rg[-1][1]},{rg[-1][3]})")
    stats = None
    if args.validate:
        stats = validate(T, args.validate)
        print(f"  validation on {stats['targets']} targets (15% on panel borders): "
              f"{stats['mismatched_targets']} mismatches vs brute force; "
              f"float64-calibration vs exact-integer view disagreements: {stats['float_vs_int_disagreements']}")
        print(f"  valid neighbours per target: mean {stats['count_mean']:.1f}, range over the bin "
              f"[{stats['sweep_min']}, {stats['sweep_max']}]; min per stratum {stats['per_stratum_min']}")
        print(f"  uniformity chi-square p-values: {stats['chi2_p']}; "
              f"P(duplicate among {S} independent global draws) = {stats['p_duplicate_K_independent']:.3f} "
              f"(stratified: 0)")
    if args.out:
        export(T, args.out, stats); print(f"  wrote {args.out}.npz/.bin/.json" + ("/.hlsli" if nE <= 4096 else ""))
    if args.plot:
        plot(T, args.plot); print(f"  wrote {args.plot}")


if __name__ == "__main__":
    main()