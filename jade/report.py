"""Leaderboards and README blocks generated from a JADE run directory (``jade report``)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau

FAMILY = {"yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo11s": "YOLO11s", "yolov10n": "YOLOv10n"}
LOADS = ("idle", "contended", "bursty")
MEDAL = {1: "🥇", 2: "🥈", 3: "🥉"}
METRIC_NAMES = {"AP50": "AP50 (offline accuracy)", "Recall (1-E)": "Recall, 1 − E",
                "-mean latency": "Mean latency (lower is better)", "-p95 latency": "p95 latency (lower is better)",
                "1-L (D=100)": "Deadline-hit rate, 1 − L (D = 100 ms)", "frame TCR (D=100)": "Frame-level TCR (D = 100 ms)",
                "TCR (D=100)": "Object-level TCR (D = 100 ms)"}


def _ladders(run):
    meta = json.loads((Path(run) / "campaign.json").read_text())
    return {k: [tuple(x) for x in v] for k, v in meta["ladders"].items()}, meta


def pretty(cfg, ladders):
    lad = ladders[cfg]
    fam = lambda m: FAMILY.get(m, m)  # noqa: E731
    if len(lad) == 1:
        m, p, s = lad[0]
        return f"{fam(m)} · {p.upper()} · {s}"
    if len({m for m, _, _ in lad}) == 1:
        return f"Adaptive · {fam(lad[0][0])} {lad[0][1].upper()} · " + "→".join(str(s) for *_, s in lad)
    steps, prev = [], None
    for m, _, s in lad:
        steps.append(f"{fam(m)}-{s}" if m != prev else str(s)); prev = m
    return f"Adaptive · {lad[0][1].upper()} · " + "→".join(steps)


def _f(x, nd=3, sign=False):
    if x is None or pd.isna(x):
        return "–"
    x = round(float(x), nd) + 0.0  # no negative zero
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def perception_leaderboard(run, cond="clean"):
    run = Path(run); lad, _ = _ladders(run)
    ps = pd.read_csv(run / "perception_summary.csv"); ps = ps[ps.cond == cond]
    rows = []
    for cfg, g in ps.groupby("cfg", sort=False):
        g = g.set_index("load")
        tcr = g.TCR.reindex([ld for ld in LOADS if ld in g.index])
        wl = tcr.idxmin()
        i = g.loc["idle"] if "idle" in g.index else g.iloc[0]
        rows.append(dict(cfg=cfg, name=pretty(cfg, lad), adaptive=len(lad[cfg]) > 1, AP50=i.AP50, recall=1 - i.E,
                         **{f"p95_{ld}": g.lat_p95.get(ld, np.nan) for ld in LOADS},
                         **{f"TCR_{ld}": g.TCR.get(ld, np.nan) for ld in LOADS},
                         worst=tcr.min(), worst_load=wl, worst_lo=g.loc[wl].get("TCR_lo", np.nan),
                         worst_hi=g.loc[wl].get("TCR_hi", np.nan), mean=tcr.mean()))
    df = pd.DataFrame(rows).sort_values(["worst", "mean", "AP50"], ascending=False).reset_index(drop=True)
    df.index += 1
    return df


def perception_markdown(df, top=None):
    out = ["| # | Configuration | AP50 | Recall | p95 latency (ms)<br>idle · cont. · bursty | TCR<br>idle | TCR<br>contended "
           "| TCR<br>bursty | **Worst-case TCR**<br>[95% CI] |", "|:-:|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"]
    for i, r in (df.head(top) if top else df).iterrows():
        lat = " · ".join("–" if pd.isna(r[f"p95_{ld}"]) else f"{r[f'p95_{ld}']:.0f}" for ld in LOADS)
        out.append(f"| {MEDAL.get(i, i)} | {r['name']} | {_f(r.AP50)} | {_f(r.recall)} | {lat} | {_f(r.TCR_idle)} "
                   f"| {_f(r.TCR_contended)} | {_f(r.TCR_bursty)} | **{_f(r.worst)}**<br><sub>[{_f(r.worst_lo)}, {_f(r.worst_hi)}]</sub> |")
    return "\n".join(out)


def application_leaderboard(run, cond="clean", variant="v30"):
    run = Path(run); lad, _ = _ladders(run)
    app = pd.read_csv(run / "app_summary.csv")
    a = app[(app.cond == cond) & (app.variant == variant)]
    rows = []
    for cfg, g in a.groupby("cfg", sort=False):
        g = g.set_index("load")
        tcw = g.TCW.reindex([ld for ld in LOADS if ld in g.index])
        i = g.loc["idle"] if "idle" in g.index else g.iloc[0]
        rows.append(dict(cfg=cfg, name=pretty(cfg, lad), **{f"TCW_{ld}": g.TCW.get(ld, np.nan) for ld in LOADS},
                         **{f"sd_{ld}": g.TCW_sd.get(ld, np.nan) for ld in LOADS},
                         worst=tcw.min(), mean=tcw.mean(), miss=i.MISS, fa=i.FA, lead=i.lead_med))
    df = pd.DataFrame(rows).sort_values(["worst", "mean"], ascending=False).reset_index(drop=True)
    df.index += 1
    o = app[(app.cfg == "ORACLE") & (app.variant == variant)]
    return df, (o.iloc[0] if len(o) else None)


def application_markdown(df, oracle=None, top=None, sd=False):
    out = ["| # | Configuration | TCW<br>idle | TCW<br>contended | TCW<br>bursty | **Worst-case TCW** | Miss<br>(idle) "
           "| False alarms<br>(idle) | Median lead<br>(idle, s) |", "|:-:|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"]
    if oracle is not None:
        v = _f(oracle.TCW)
        out.append(f"| – | *Oracle: annotated boxes, zero latency* | {v} | {v} | {v} | *{v}* | {_f(oracle.MISS)} "
                   f"| {_f(oracle.FA)} | {_f(oracle.lead_med, 2)} |")
    cell = lambda r, ld: _f(r[f"TCW_{ld}"]) + (f" ± {r[f'sd_{ld}']:.3f}" if sd and not pd.isna(r[f'sd_{ld}']) else "")  # noqa: E731
    for i, r in (df.head(top) if top else df).iterrows():
        out.append(f"| {MEDAL.get(i, i)} | {r['name']} | {cell(r, 'idle')} | {cell(r, 'contended')} | {cell(r, 'bursty')} "
                   f"| **{_f(r.worst)}** | {_f(r.miss)} | {_f(r.fa)} | {_f(r.lead, 2)} |")
    return "\n".join(out)


def coupling_markdown(run, cond="clean"):
    run = Path(run); lad, _ = _ladders(run)
    ps = pd.read_csv(run / "perception_summary.csv"); c = ps[ps.cond == cond]
    fixed = c[(~c.adaptive) & (c.load == "bursty") & (c.L > 0.005) & (c.L < 0.995)]
    adp = c[c.adaptive & c.load.isin(["bursty", "contended"]) & (c.L > 0)]
    out = ["| Configuration (load) | E | L | O | Overlap J | Lift λ [95% CI] | P(late ∣ wrong) | P(late ∣ correct) "
           "| Gap Δ = O − E·L |", "|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"]
    for _, r in pd.concat([fixed, adp]).iterrows():
        out.append(f"| {pretty(r.cfg, lad)} ({r.load}) | {_f(r.E)} | {_f(r.L)} | {_f(r.O)} | {_f(r.J)} "
                   f"| {_f(r.lift)} [{_f(r.get('lift_lo'), 2)}, {_f(r.get('lift_hi'), 2)}] | {_f(r.pLW)} | {_f(r.pLC)} "
                   f"| {_f(r.gap, sign=True)} |")
    return "\n".join(out)


def robustness_markdown(run):
    run = Path(run); lad, _ = _ladders(run)
    ps = pd.read_csv(run / "perception_summary.csv")
    nt = ps[(ps.cond == "night") & (ps.load == "bursty")].sort_values(["TCR", "E"], ascending=[False, True])
    names = list(nt.cfg)
    out = ["| Configuration | Recall<br>clean | Recall<br>night | Recall<br>blur | TCR bursty<br>clean | TCR bursty<br>night |",
           "|:--|:-:|:-:|:-:|:-:|:-:|"]
    get = lambda cond, cfg, load, col: ps[(ps.cond == cond) & (ps.cfg == cfg) & (ps.load == load)][col]  # noqa: E731
    for cfg in names:
        v = [get(k, cfg, "idle", "E") for k in ("clean", "night", "blur")]
        t = [get(k, cfg, "bursty", "TCR") for k in ("clean", "night")]
        cells = [_f(1 - x.iloc[0]) if len(x) else "–" for x in v] + [_f(x.iloc[0]) if len(x) else "–" for x in t]
        out.append(f"| {pretty(cfg, lad)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def predictiveness_markdown(run):
    p = pd.read_csv(Path(run) / "predictiveness.csv")
    p = p[~p.metric.str.startswith("TCR (best")]
    best = p.kendall_tau.max()
    out = ["| Perception metric | Kendall τ with warning TCW |", "|:--|:-:|"]
    for _, r in p.sort_values("kendall_tau").iterrows():
        name = METRIC_NAMES.get(r.metric, r.metric)
        out.append(f"| **{name}** | **{r.kendall_tau:.2f}** |" if r.kendall_tau == best else f"| {name} | {r.kendall_tau:.2f} |")
    return "\n".join(out)


def resolution_stats(run):
    app = pd.read_csv(Path(run) / "app_summary.csv")
    a = app[app.cond == "clean"].pivot_table(index=["cfg", "load"], columns="variant", values="TCW").dropna()
    spread = lambda col: a[col].groupby(level=0).agg(lambda s: s.max() - s.min()).mean()  # noqa: E731
    o = app[app.cfg == "ORACLE"].set_index("variant").TCW
    return dict(tau_events=kendalltau(a.v30, a.gt2)[0], tau_keyframes=kendalltau(a.v30, a.kf2)[0],
                inflation=float((a.gt2 - a.v30).mean()), spread_30=float(spread("v30")), spread_2=float(spread("kf2")),
                oracle_30=float(o.get("v30", np.nan)), oracle_2=float(o.get("gt2", np.nan)))


def resolution_markdown(run):
    s = resolution_stats(run)
    return "\n".join([
        "| Annotation / evaluation rate | Ranking agreement with 30 Hz (Kendall τ) | Mean TCW shift | Mean TCW spread across loads |",
        "|:--|:-:|:-:|:-:|",
        f"| 30 Hz events, 30 Hz perception (reference) | 1.00 | – | {s['spread_30']:.3f} |",
        f"| 2 Hz events, 30 Hz perception | {s['tau_events']:.2f} | {s['inflation']:+.3f} | – |",
        f"| 2 Hz events, 2 Hz keyframe-only perception | {s['tau_keyframes']:.2f} | – | {s['spread_2']:.3f} |"])


def readme_blocks(run, top=10):
    pl = perception_leaderboard(run)
    al, oracle = application_leaderboard(run)
    return {"perception": perception_markdown(pl, top), "application": application_markdown(al, oracle, top),
            "coupling": coupling_markdown(run), "predictiveness": predictiveness_markdown(run),
            "resolution": resolution_markdown(run), "robustness": robustness_markdown(run)}


def update_readme(readme, blocks):
    text = Path(readme).read_text()
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- jade:begin {name} -->)(.*?)(<!-- jade:end {name} -->)", re.S)
        text = pat.sub(lambda m, b=body: f"{m.group(1)}\n{b}\n{m.group(3)}", text)
    Path(readme).write_text(text)


def write_leaderboard(run, out=None):
    run = Path(run); out = Path(out) if out else run / "LEADERBOARD.md"
    _, meta = _ladders(run)
    plat = {}
    if (run / "platform.yaml").exists():
        plat = yaml.safe_load((run / "platform.yaml").read_text()) or {}
    pl = perception_leaderboard(run)
    parts = [f"# JADE-Bench leaderboard · `{plat.get('name', run.name)}`", "",
             f"> **Platform** {plat.get('summary', 'see platform.yaml')}  ",
             f"> **Protocol** JADE v{meta.get('protocol', '1.0')} · deadline D = {meta['config'].get('deadline_ms', 100)} ms · "
             f"{meta.get('n_events', '?')} KITTI pedestrian events per run · ranked by worst-case TCR over the three CPU-load conditions",
             "", "## Track P · perception, clean inputs", "", perception_markdown(pl), "",
             "## Track P · degraded inputs", "", robustness_markdown(run), "",
             "## Coupling of errors and timeouts", "", coupling_markdown(run), ""]
    if (run / "app_summary.csv").exists():
        al, oracle = application_leaderboard(run)
        parts += ["## Track A · pedestrian conflict warning (JAAD, 30 Hz)", "",
                  "Mean ± standard deviation over three replay seeds; ranked by worst-case TCW.", "",
                  application_markdown(al, oracle, sd=True), "",
                  "## Which perception metric predicts the warning outcome?", "", predictiveness_markdown(run), "",
                  "## Track R · temporal resolution of the reference annotation", "", resolution_markdown(run), ""]
    out.write_text("\n".join(parts))
    return out
