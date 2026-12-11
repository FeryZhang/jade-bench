"""Application layer of JADE: log replay of a pedestrian conflict-warning task on JAAD (30 fps).

Perception outputs are driven by the measured outcome model of each configuration (detection
probability by object scale and visibility, localisation residuals, both estimated from the KITTI
per-sample logs) and by the measured latency/level trace of the same configuration under the same
load, so every warning is time-stamped with the true output time of the perception result that
triggered it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .campaign import Campaign
from .logstore import LogStore

FPS = 30.0
HB = np.array([0, 10, 14, 18, 24, 32, 44, 60, 85, 1e9])  # bins of network-input box height (px)
NB = len(HB) - 1
DEFAULTS = dict(u_c=1.0, h_min=100.0, T_h=2.0, Tw=1.0, min_obs=4, span=0.3, T_req=1.0, pre=1.0, late_tol=1.0)
PLAN = dict(conditions=["clean", "night"], resolution_variants=["clean"], seeds=[1, 2, 3],
            keyframe_seeds=[1, 2], keyframe_stride=15)


def load_params(config=None):
    par, plan = dict(DEFAULTS), dict(PLAN)
    if config:
        with open(config) as fh:
            y = yaml.safe_load(fh) or {}
        par.update(y.get("warning") or {})
        plan.update(y.get("replay") or {})
    return par, plan


def isotonic(k, n):
    """Pool-adjacent-violators fit of a rate that is non-decreasing in object scale; empty bins take
    the value interpolated from the nearest populated bins."""
    idx = np.flatnonzero(n > 0)
    if len(idx) == 0:
        return np.zeros(len(n))
    vals, wts, blocks = list(k[idx] / n[idx]), list(n[idx]), [[i] for i in range(len(idx))]
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1] + 1e-12:
            vals[i] = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / (wts[i] + wts[i + 1])
            wts[i] += wts[i + 1]; blocks[i] += blocks[i + 1]
            del vals[i + 1], wts[i + 1], blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    fit = np.zeros(len(idx))
    for v, bl in zip(vals, blocks):
        fit[bl] = v
    return np.interp(np.arange(len(n)), idx, fit)


class OutcomeModel:
    """P(detect | input-height bin, visibility) and localisation-residual pools per
    (condition, model, precision, input size), estimated from the per-sample perception logs."""

    def __init__(self, run_dir, conds, ladders, widths):
        W = np.asarray(widths, float)
        store = run_dir if isinstance(run_dir, LogStore) else LogStore(run_dir)
        parts = []
        for cond, cfg, load in store.event_runs():  # canonical pooling order
            if cond not in conds or (load != "idle" and len(ladders[cfg]) == 1):
                continue
            e = store.events(cond, cfg, load)[["img", "h", "occ", "trunc", "correct", "gx1", "gy1", "gx2", "gy2",
                                                "dx1", "dy1", "dx2", "dy2", "level"]].copy()
            lad = ladders[cfg]
            e["m"] = [lad[l][0] for l in e.level]; e["p"] = [lad[l][1] for l in e.level]
            e["S"] = [lad[l][2] for l in e.level]; e["cond"] = cond
            parts.append(e)
        E = pd.concat(parts, ignore_index=True)
        E["bin"] = np.clip(np.digitize(E.h * E.S / W[E.img.to_numpy()], HB) - 1, 0, NB - 1)
        E["vis"] = ((E.occ >= 0.25) | E.trunc.astype(bool)).astype(int)
        gh = E.gy2 - E.gy1
        E["du"] = ((E.dx1 + E.dx2) / 2 - (E.gx1 + E.gx2) / 2) / gh
        E["dl"] = np.log((E.dy2 - E.dy1) / gh)
        E["correct"] = E.correct.astype(bool)
        self.tab, self.pool = {}, {}
        for key, g in E.groupby(["cond", "m", "p", "S"]):
            t = np.zeros((NB, 2))
            for v in (0, 1):
                gv = g[g.vis == v] if (g.vis == v).sum() >= 20 else g
                k = np.array([gv.correct[gv.bin == b].sum() for b in range(NB)], float)
                n = np.array([(gv.bin == b).sum() for b in range(NB)], float)
                t[:, v] = isotonic(k, n)
            self.tab[key] = t
            c = g[g.correct]
            allp = c[["du", "dl"]].to_numpy()
            self.pool[key] = [c[c.bin == b][["du", "dl"]].to_numpy() if (c.bin == b).sum() >= 10 else allp
                              for b in range(NB)]


def gt_events(clips, gt_stride, par=DEFAULTS):
    """Reference conflict events from the annotated (future) trajectories: first time a pedestrian is
    inside the ego corridor (|u| <= u_c, u = lateral offset in body heights) and within range."""
    ev = {}
    run = 3 if gt_stride == 1 else 1
    for ci, c in enumerate(clips):
        W, H = c["W"], c["H"]; hmin = par["h_min"] * H / 1080.0
        for pi, p in enumerate(c["peds"]):
            fr, b = p["frames"], p["boxes"]
            if (fr[-1] - fr[0]) / FPS < par["pre"]:
                ev[(ci, pi)] = ("short", np.nan); continue
            sel = (fr % gt_stride) == 0
            f, bb = fr[sel], b[sel].astype(float)
            if len(f) < run:
                ev[(ci, pi)] = ("short", np.nan); continue
            h = bb[:, 3] - bb[:, 1]; u = ((bb[:, 0] + bb[:, 2]) / 2 - W / 2) / h
            inz = ((np.abs(u) <= par["u_c"]) & (h >= hmin)).astype(int)
            ok = np.flatnonzero(np.convolve(inz, np.ones(run, int), "valid") == run)
            if len(ok) == 0:
                ev[(ci, pi)] = ("neg", np.nan)
            else:
                te = f[ok[0]] / FPS
                ev[(ci, pi)] = ("excl", te) if te - fr[0] / FPS < par["pre"] else ("event", te)
    return ev


def schedule(n, lat, lvl, rng, stride):
    """Single-worker perception loop over a 30 fps stream: when free, take the newest captured
    (key)frame, otherwise wait for the next one; each job consumes the next measured latency."""
    L = len(lat); pos = int(rng.integers(L)); t = 0.0; k_last = -stride
    ks, to, lv = [], [], []
    while True:
        k = int(np.floor(t * FPS / stride + 1e-9)) * stride
        if k <= k_last:
            k = k_last + stride; t = max(t, k / FPS)
        if k >= n:
            break
        t += lat[pos % L]; ks.append(k); to.append(t); lv.append(lvl[pos % L]); pos += 1; k_last = k
    return np.array(ks, int), np.array(to), np.array(lv, int)


def first_warning(t_obs, t_out, u, g, hmin, stride, par=DEFAULTS):
    """Constant-velocity estimate of u and of g = 1/h over a sliding window; warn when the predicted
    time to enter the conflict zone (lateral AND range condition) is at most T_h."""
    mo = par["min_obs"] if stride == 1 else 3
    n = len(t_obs)
    if n < mo:
        return np.nan
    Tw = par["Tw"] if stride == 1 else max(par["Tw"], 2.5 * stride / FPS)
    tr = t_obs - t_obs[0]
    a = np.searchsorted(tr, tr - Tw - 1e-9, side="left"); bnd = np.arange(n) + 1
    cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])  # noqa: E731
    St, Su, Sg, Stt, Stu, Stg = cs(tr), cs(u), cs(g), cs(tr * tr), cs(tr * u), cs(tr * g)
    N = (bnd - a).astype(float)
    st, su, sg = St[bnd] - St[a], Su[bnd] - Su[a], Sg[bnd] - Sg[a]
    stt, stu, stg = Stt[bnd] - Stt[a], Stu[bnd] - Stu[a], Stg[bnd] - Stg[a]
    den = N * stt - st * st
    valid = (N >= mo) & ((tr - tr[a]) >= par["span"]) & (den > 1e-12)
    den = np.where(valid, den, 1.0)
    vu, vg = (N * stu - st * su) / den, (N * stg - st * sg) / den
    mt = st / N
    uh = su / N + vu * (tr - mt); gh = sg / N + vg * (tr - mt)
    d = np.abs(uh) - par["u_c"]
    tl = np.where(d <= 0, 0.0, np.where(np.sign(uh) * vu < 0, d / np.maximum(np.abs(vu), 1e-9), np.inf))
    g0 = 1.0 / hmin
    tz = np.where(gh <= g0, 0.0, np.where(vg < 0, (gh - g0) / np.maximum(-vg, 1e-12), np.inf))
    j = np.flatnonzero(valid & (np.maximum(tl, tz) <= par["T_h"]))
    return t_out[j[0]] if len(j) else np.nan


def simulate(clips, om, run_dir, ladders, cond, cfg, load, seed, par=DEFAULTS, stride=1, oracle=False,
             max_clips=None):
    """Replay every clip with one configuration and load; returns the first warning time per track."""
    rng = np.random.default_rng(seed)
    if not oracle:
        store = run_dir if isinstance(run_dir, LogStore) else LogStore(run_dir)
        fr = store.frames(cond, cfg, load)
        lat, lvl = fr.lat_ms.to_numpy() / 1000.0, fr.level.to_numpy()
        keys = [(cond,) + tuple(lv) for lv in ladders[cfg]]
    out = []
    for ci, c in enumerate(clips[:max_clips]):
        n, W, H = c["n"], c["W"], c["H"]; hmin = par["h_min"] * H / 1080.0
        if oracle:
            ks = np.arange(0, n, stride); to = ks / FPS; lv = np.zeros(len(ks), int)
        else:
            ks, to, lv = schedule(n, lat, lvl, rng, stride)
        for pi, p in enumerate(c["peds"]):
            fr_p = p["frames"]
            if (fr_p[-1] - fr_p[0]) / FPS < par["pre"]:
                continue
            idc = np.clip(np.searchsorted(fr_p, ks), 0, len(fr_p) - 1)
            has = fr_p[idc] == ks
            tw = np.nan
            if has.any():
                j = idc[has]; kk = ks[has]; tt = to[has]; ll = lv[has]
                b = p["boxes"][j].astype(float)
                hg = b[:, 3] - b[:, 1]; cx = (b[:, 0] + b[:, 2]) / 2; occ = p["occ"][j]
                det = np.ones(len(j), bool); du = np.zeros(len(j)); dl = np.zeros(len(j))
                if not oracle:
                    for L_ in np.unique(ll):
                        m = ll == L_; key = keys[L_]
                        bins = np.clip(np.digitize(hg[m] * key[3] / W, HB) - 1, 0, NB - 1)
                        pdet = om.tab[key][bins, (occ[m] == 1).astype(int)]
                        pdet = np.where(occ[m] == 2, 0.0, pdet)
                        dm = rng.random(m.sum()) < pdet
                        r = np.zeros((m.sum(), 2))
                        for bb in np.unique(bins[dm]):
                            q = om.pool[key][bb]; sel = dm & (bins == bb)
                            r[sel] = q[rng.integers(len(q), size=sel.sum())]
                        det[m] = dm; du[m] = r[:, 0]; dl[m] = r[:, 1]
                if det.sum() >= 1:
                    ho = hg[det] * np.exp(dl[det]); co = cx[det] + du[det] * hg[det]
                    tw = first_warning(kk[det] / FPS, tt[det], (co - W / 2) / ho, 1.0 / ho, hmin, stride, par)
            out.append((ci, pi, tw))
    return pd.DataFrame(out, columns=["clip", "ped", "t_w"])


def label(df, ev):
    s = [ev[(c, p)] for c, p in zip(df["clip"], df["ped"])]
    df = df.copy(); df["status"] = [x[0] for x in s]; df["t_e"] = [x[1] for x in s]
    return df


def summarize(df, par=DEFAULTS):
    ev = df[df.status == "event"]; ng = df[df.status == "neg"]
    lead = (ev.t_e - ev.t_w).to_numpy()
    warned = np.isfinite(lead) & (lead >= -par["late_tol"])
    tc = warned & (lead >= par["T_req"])
    return dict(n_ev=len(ev), n_neg=len(ng), TCW=tc.mean(), LATE=(warned & ~tc).mean(), MISS=1 - warned.mean(),
                FA=np.isfinite(ng.t_w.to_numpy()).mean(),
                lead_med=float(np.median(lead[warned])) if warned.any() else np.nan,
                lead_mean=float(lead[warned].mean()) if warned.any() else np.nan)


def replay(run_dir, tracks, config=None, out_dir=None, max_clips=None, only=None, log=print):
    """Replay the warning task for every measured (condition, configuration, load) of a run."""
    from .datasets.jaad import load_tracks

    run = Path(run_dir); store = LogStore(run)
    out = Path(out_dir) if out_dir else run
    out.mkdir(parents=True, exist_ok=True)
    par, plan = load_params(config)
    meta = json.loads((run / "campaign.json").read_text())
    ladders = {k: [tuple(x) for x in v] for k, v in meta["ladders"].items()}
    widths = json.loads((run / "index.json").read_text())["W"]
    clips = tracks if isinstance(tracks, list) else load_tracks(tracks)
    ks = int(plan["keyframe_stride"])
    ev1, evk = gt_events(clips, 1, par), gt_events(clips, ks, par)
    rows, leads = [], []

    def keep(df, ev, tag):
        d = label(df, ev); rows.append({**tag, **summarize(d, par)})
        e = d[d.status == "event"]
        for c_, p_, l_ in zip(e["clip"], e["ped"], (e.t_e - e.t_w).to_numpy()):
            leads.append((tag["cond"], tag["cfg"], tag["load"], tag["seed"], tag["variant"], c_, p_, l_))

    o1 = simulate(clips, None, store, ladders, None, "ORACLE", None, 0, par, oracle=True, max_clips=max_clips)
    keep(o1, ev1, dict(cond="-", cfg="ORACLE", load="-", seed=0, variant="v30"))
    keep(o1, evk, dict(cond="-", cfg="ORACLE", load="-", seed=0, variant="gt2"))
    ok = simulate(clips, None, store, ladders, None, "ORACLE", None, 0, par, stride=ks, oracle=True, max_clips=max_clips)
    keep(ok, evk, dict(cond="-", cfg="ORACLE", load="-", seed=0, variant="kf2"))
    for cond, cfgs, loads in Campaign(meta["config"]).plan():
        if cond not in plan["conditions"]:
            continue
        om = OutcomeModel(store, [cond], ladders, widths)
        for cfg in cfgs:
            if only and cfg not in only:
                continue
            for load in loads:
                if not store.has(cond, cfg, load):
                    continue
                for seed in plan["seeds"]:
                    r = simulate(clips, om, store, ladders, cond, cfg, load, seed, par, max_clips=max_clips)
                    keep(r, ev1, dict(cond=cond, cfg=cfg, load=load, seed=seed, variant="v30"))
                    if cond in plan["resolution_variants"]:
                        keep(r, evk, dict(cond=cond, cfg=cfg, load=load, seed=seed, variant="gt2"))
                        if seed in plan["keyframe_seeds"]:
                            rk = simulate(clips, om, store, ladders, cond, cfg, load, seed, par, stride=ks,
                                          max_clips=max_clips)
                            keep(rk, evk, dict(cond=cond, cfg=cfg, load=load, seed=seed, variant="kf2"))
            log(f"replay {cond} {cfg}")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "replay_summary.csv", index=False)
    pd.DataFrame(leads, columns=["cond", "cfg", "load", "seed", "variant", "clip", "ped", "lead"]).to_csv(
        out / "replay_leads.csv.gz", index=False)
    (out / "replay_params.json").write_text(json.dumps(dict(warning=par, replay=plan, fps=FPS), indent=1))
    return summary
