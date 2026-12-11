"""Perception-level and application-level summaries of a JADE run directory."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from .logstore import LogStore
from .metrics import average_precision, bootstrap, deadline_sweep, decompose

D_MAIN = 100.0
D_GRID = np.arange(10, 401, 5.0)
_KEYS = ("E", "L", "O", "TCR", "J", "lift", "pLW", "pLC", "indep", "gap")


def ladders_of(run_dir) -> dict:
    meta = json.loads((Path(run_dir) / "campaign.json").read_text())
    return {k: [tuple(x) for x in v] for k, v in meta["ladders"].items()}


def _rho(a, b) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spearmanr(a, b)[0]


def perception(run_dir, out_dir=None, deadline: float = D_MAIN, grid=D_GRID, n_boot: int = 1000,
               seed: int = 0, log=print):
    """Four-outcome decomposition, coupling, strata, latency and AP50 of every measured run."""
    run = Path(run_dir); logs = run / "logs"; store = LogStore(run)
    out = Path(out_dir) if out_dir else run
    out.mkdir(parents=True, exist_ok=True)
    ladders = ladders_of(run)
    rows, sweeps, chk = [], [], {}
    for cond, cfg, load in store.runs():
        fr = store.frames(cond, cfg, load)
        ev = store.events(cond, cfg, load)
        lad = ladders[cfg]
        adp = len(lad) > 1
        c = ev.correct.to_numpy().astype(bool)
        lat = ev.lat_ms.to_numpy()
        hard = ev.hard.to_numpy().astype(bool)
        if not adp:
            chk.setdefault((cond, cfg), []).append(c)
        r = dict(cond=cond, cfg=cfg, load=load, family="ADP" if adp else lad[0][0], prec=lad[0][1],
                 S=0 if adp else lad[0][2], adaptive=adp, n_obj=len(ev), n_frames=len(fr))
        d = decompose(c, lat, deadline).as_dict()
        r.update({k: d[k] for k in _KEYS})
        for tag, m in (("hard", hard), ("norm", ~hard)):
            d = decompose(c[m], lat[m], deadline).as_dict() if m.any() else dict(E=np.nan, L=np.nan, TCR=np.nan)
            r.update({f"E_{tag}": d["E"], f"L_{tag}": d["L"], f"TCR_{tag}": d["TCR"]})
        d = decompose((fr.n_tp >= fr.n_gt).to_numpy(), fr.lat_ms.to_numpy(), deadline).as_dict()
        r.update(fE=d["E"], fL=d["L"], fO=d["O"], fTCR=d["TCR"], fp_per_frame=fr.n_fp.mean())
        q = fr.lat_ms.quantile([0.5, 0.95, 0.99]).to_numpy()
        r.update(lat_mean=fr.lat_ms.mean(), lat_p50=q[0], lat_p95=q[1], lat_p99=q[2], lat_max=fr.lat_ms.max(),
                 pre_ms=fr.pre_ms.mean(), inf_ms=fr.inf_ms.mean(), post_ms=fr.post_ms.mean(),
                 cpu_share=fr.cpu_share.mean(), mean_res=fr.res.mean(), frac_top=(fr.level == 0).mean())
        ap = store.ap(cond, cfg, load) or store.ap(cond, cfg, "idle")
        r["AP50"] = average_precision(*ap) if ap else np.nan
        miss_frac = (fr.n_gt - fr.n_tp) / fr.n_gt
        r["rho_ndet_post"] = _rho(fr.n_det, fr.post_ms)
        r["rho_ngt_lat"] = _rho(fr.n_gt, fr.lat_ms)
        r["rho_miss_lat"] = _rho(miss_frac, fr.lat_ms)
        if n_boot:
            b = bootstrap(c, lat, deadline, cluster=ev.img.to_numpy(), n_boot=n_boot, seed=seed)
            for k in ("TCR", "lift", "gap"):
                r[f"{k}_lo"], r[f"{k}_hi"] = b.loc[k, "lo"], b.loc[k, "hi"]
        rows.append(r)
        s = deadline_sweep(c, lat, grid)
        s.insert(0, "load", load); s.insert(0, "cfg", cfg); s.insert(0, "cond", cond)
        sweeps.append(s)
    if not rows:
        raise FileNotFoundError(f"no frame logs in {logs}")
    ps = pd.DataFrame(rows)
    sw = pd.concat(sweeps, ignore_index=True)
    ps.to_csv(out / "perception_summary.csv", index=False)
    sw.to_csv(out / "deadline_sweep.csv", index=False)
    varying = sorted(f"{k[0]}/{k[1]}" for k, v in chk.items() if any((a != v[0]).any() for a in v[1:]))
    checks = dict(runs=len(ps), events=int(ps.n_obj.sum()), frames=int(ps.n_frames.sum()),
                  fixed_configs_with_load_dependent_correctness=varying)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    log(f"perception: {checks['runs']} runs, {checks['events']:,} events, {checks['frames']:,} frames -> {out}")
    return ps, sw


def application(run_dir, out_dir=None, log=print):
    """Warning-level summaries and the predictiveness of perception metrics for warning outcomes."""
    run = Path(run_dir)
    out = Path(out_dir) if out_dir else run
    src = lambda name: out / name if (out / name).exists() else run / name  # noqa: E731
    rs = pd.read_csv(run / "replay_summary.csv")
    g = rs.groupby(["cond", "cfg", "load", "variant"])[["TCW", "LATE", "MISS", "FA", "lead_med", "lead_mean"]]
    app = g.mean().join(g.std(), rsuffix="_sd").reset_index()
    app.to_csv(out / "app_summary.csv", index=False)
    ps = pd.read_csv(src("perception_summary.csv"))
    m = ps[ps.cond == "clean"].merge(app[(app.cond == "clean") & (app.variant == "v30")][
        ["cfg", "load", "TCW", "MISS", "LATE", "FA", "lead_med"]], on=["cfg", "load"])
    sw = pd.read_csv(src("deadline_sweep.csv"))
    sw = sw[sw.cond == "clean"]
    pred = []
    for name, x in [("AP50", m.AP50), ("Recall (1-E)", 1 - m.E), ("-mean latency", -m.lat_mean),
                    ("-p95 latency", -m.lat_p95), ("1-L (D=100)", 1 - m.L), ("TCR (D=100)", m.TCR),
                    ("frame TCR (D=100)", m.fTCR)]:
        t, p = kendalltau(x, m.TCW)
        pred.append((name, t, p))
    best = []
    for D, s in sw.groupby("D"):
        mm = m[["cfg", "load", "TCW"]].merge(s[["cfg", "load", "TCR"]], on=["cfg", "load"], suffixes=("_x", ""))
        best.append((D, kendalltau(mm.TCR, mm.TCW)[0]))
    best = pd.DataFrame(best, columns=["D", "tau"])
    bd = best.loc[best.tau.idxmax()]
    pred.append((f"TCR (best D={bd.D:.0f})", bd.tau, np.nan))
    pd.DataFrame(pred, columns=["metric", "kendall_tau", "p"]).to_csv(out / "predictiveness.csv", index=False)
    best.to_csv(out / "tau_vs_deadline.csv", index=False)
    log(f"application: {len(app)} (condition, configuration, load, variant) cells -> {out}")
    return app
