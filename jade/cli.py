"""Command-line interface of JADE-Bench; run ``jade --help`` for the commands."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import PROTOCOL_VERSION, __version__, paths


def _read(path):
    import pandas as pd
    p = str(path)
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)


def _latency_column(df, name):
    if name:
        return name
    return next((c for c in ("lat_ms", "latency_ms", "latency") if c in df.columns), None)


def _select(df, run):
    keyed = {"cond", "cfg", "load"} <= set(df.columns)
    if not run:
        if keyed and df[["cond", "cfg", "load"]].drop_duplicates().shape[0] > 1:
            print("note: this packed log holds several runs; select one with --run CONDITION/CONFIG/LOAD", file=sys.stderr)
        return df
    parts = run.split("/")
    if len(parts) != 3 or not keyed:
        sys.exit("error: --run expects CONDITION/CONFIG/LOAD and a packed log with cond, cfg and load columns")
    df = df[(df["cond"] == parts[0]) & (df["cfg"] == parts[1]) & (df["load"] == parts[2])]
    if df.empty:
        sys.exit(f"error: no events for run {run}")
    return df


def cmd_metrics(a):
    from .metrics import bootstrap, decompose, format_decomposition
    df = _select(_read(a.log), a.run)
    lat = _latency_column(df, a.latency)
    if a.correct not in df.columns or lat is None:
        sys.exit(f"error: {a.log} needs a '{a.correct}' column and a latency column "
                 "(lat_ms, latency_ms or latency; see --correct / --latency)")
    d = decompose(df[a.correct], df[lat], a.deadline)
    ci = None
    if a.boot > 0:
        cl = df[a.cluster].to_numpy() if a.cluster else None
        ci = bootstrap(df[a.correct], df[lat], a.deadline, cluster=cl, n_boot=a.boot, seed=a.seed)
    if a.json:
        out = d.as_dict()
        if ci is not None:
            out["ci95"] = {k: [float(r.lo), float(r.hi)] for k, r in ci.iterrows()}
        print(json.dumps(out, indent=2))
        return
    print(format_decomposition(d, ci, unit=a.unit))
    if ci is not None:
        k = df[a.cluster].nunique() if a.cluster else len(df)
        what = f"clusters of '{a.cluster}'" if a.cluster else "events"
        print(f"  95% CIs: percentile bootstrap, {a.boot:,} resamples of {k:,} {what}")


def cmd_sweep(a):
    import numpy as np

    from .metrics import deadline_sweep
    df = _select(_read(a.log), a.run)
    lo, hi, step = (float(x) for x in a.deadlines.split(":"))
    sw = deadline_sweep(df[a.correct], df[_latency_column(df, a.latency)], np.arange(lo, hi + step / 2, step))
    if a.out:
        sw.to_csv(a.out, index=False)
        print(f"wrote {a.out} ({len(sw)} deadlines)")
    else:
        print(sw.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def cmd_validate(a):
    from .schema import validate_run
    problems = validate_run(a.run)
    if problems:
        print("\n".join(f"✗ {p}" for p in problems))
        sys.exit(1)
    print(f"✓ {a.run} conforms to the JADE log format v{PROTOCOL_VERSION}")


def cmd_quantize(a):
    from .campaign import Campaign
    from .quantize import calibration_files, quantize
    camp = Campaign(a.config)
    q = camp.cfg.get("quantization") or {}
    files = calibration_files(a.kitti or paths.KITTI, n=q.get("calibration_images", 64), seed=q.get("seed", 0))
    for m in camp.cfg["models"]:
        for s in camp.cfg["input_sizes"]:
            dst, ne = quantize(m, s, files, a.models or paths.MODELS, q.get("method", "minmax"))
            print(f"{m} @ {s}: {dst} ({ne} head operators kept in FP32)")


def cmd_bench(a):
    from .harness import run_campaign
    run_campaign(a.config, a.out, kitti_root=a.kitti, model_dir=a.models, limit=a.limit, pack=a.pack)


def cmd_pack(a):
    from .logstore import pack
    print(f"packed {pack(a.run, remove=not a.keep)}")


def cmd_prepare_jaad(a):
    from .datasets.jaad import build_tracks, save_tracks, summary
    clips = build_tracks(a.jaad)
    save_tracks(clips, a.out)
    print(f"{summary(clips)} -> {a.out}")


def cmd_analyze(a):
    from .analysis import application, perception
    perception(a.run, out_dir=a.out, deadline=a.deadline, n_boot=a.boot)
    if not a.no_application and (Path(a.run) / "replay_summary.csv").exists():
        application(a.run, out_dir=a.out)


def cmd_replay(a):
    from .replay import replay
    config = a.config if a.config and Path(a.config).exists() else None
    replay(a.run, a.tracks, config=config, out_dir=a.out, max_clips=a.max_clips)


def cmd_figures(a):
    from .figures import make_figures
    for p in make_figures(a.run, a.out):
        print(p)


def cmd_report(a):
    from .report import readme_blocks, update_readme, write_leaderboard
    print(f"wrote {write_leaderboard(a.run, a.out)}")
    if a.readme:
        update_readme(a.readme, readme_blocks(a.run))
        print(f"refreshed the leaderboard blocks of {a.readme}")


def build_parser():
    p = argparse.ArgumentParser(prog="jade", description="JADE-Bench: joint accuracy-deadline evaluation of "
                                "compressed models for embedded perception.")
    p.add_argument("--version", action="version", version=f"jade-bench {__version__} (JADE protocol v{PROTOCOL_VERSION})")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    m = sub.add_parser("metrics", help="four-outcome decomposition of any event log (CSV or Parquet)")
    m.add_argument("log")
    m.add_argument("--run", default=None, help="CONDITION/CONFIG/LOAD of one run in a packed log")
    m.add_argument("--deadline", "-D", type=float, default=100.0)
    m.add_argument("--correct", default="correct", help="boolean quality column (default: correct)")
    m.add_argument("--latency", default=None, help="latency column (default: lat_ms / latency_ms / latency)")
    m.add_argument("--cluster", default=None, help="column resampled as a cluster, e.g. the frame index")
    m.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for 95%% CIs (0 = none)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--unit", default="ms")
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_metrics)

    s = sub.add_parser("sweep", help="TCR(D) and companions over a grid of deadlines")
    s.add_argument("log")
    s.add_argument("--run", default=None, help="CONDITION/CONFIG/LOAD of one run in a packed log")
    s.add_argument("--deadlines", default="10:400:5", help="lo:hi:step (default 10:400:5)")
    s.add_argument("--correct", default="correct")
    s.add_argument("--latency", default=None)
    s.add_argument("--out", "-o")
    s.set_defaults(func=cmd_sweep)

    v = sub.add_parser("validate", help="check a run directory against the JADE log format")
    v.add_argument("run")
    v.set_defaults(func=cmd_validate)

    q = sub.add_parser("quantize", help="INT8 static post-training quantization of the exported models")
    q.add_argument("--config", default="configs/jade_v1.yaml")
    q.add_argument("--kitti", default=None)
    q.add_argument("--models", default=None)
    q.set_defaults(func=cmd_quantize)

    b = sub.add_parser("bench", help="measure a campaign (perception layer)")
    b.add_argument("--config", default="configs/jade_v1.yaml")
    b.add_argument("--out", required=True, help="run directory to create or resume")
    b.add_argument("--kitti", default=None)
    b.add_argument("--models", default=None)
    b.add_argument("--limit", type=int, default=None, help="use only the first N evaluation images")
    b.add_argument("--pack", action="store_true", help="pack the per-run logs into three files when done")
    b.set_defaults(func=cmd_bench)

    pk = sub.add_parser("pack", help="pack per-run logs into events.csv.gz, frames.csv.gz and ap.npz")
    pk.add_argument("run")
    pk.add_argument("--keep", action="store_true", help="keep the per-run files")
    pk.set_defaults(func=cmd_pack)

    j = sub.add_parser("prepare-jaad", help="convert the JAAD annotations into track tables")
    j.add_argument("--jaad", default=str(paths.JAAD))
    j.add_argument("--out", default=str(paths.TRACKS))
    j.set_defaults(func=cmd_prepare_jaad)

    an = sub.add_parser("analyze", help="perception (and application) summaries of a run directory")
    an.add_argument("run")
    an.add_argument("--out", default=None, help="write the summaries here instead of into the run directory")
    an.add_argument("--deadline", "-D", type=float, default=100.0)
    an.add_argument("--boot", type=int, default=1000)
    an.add_argument("--no-application", action="store_true")
    an.set_defaults(func=cmd_analyze)

    r = sub.add_parser("replay", help="application layer: pedestrian conflict-warning log replay on JAAD")
    r.add_argument("run")
    r.add_argument("--tracks", default=str(paths.TRACKS))
    r.add_argument("--config", default="configs/replay_pedestrian_warning.yaml")
    r.add_argument("--out", default=None)
    r.add_argument("--max-clips", type=int, default=None)
    r.set_defaults(func=cmd_replay)

    f = sub.add_parser("figures", help="render the paper figures of a run directory")
    f.add_argument("run")
    f.add_argument("--out", default=None)
    f.set_defaults(func=cmd_figures)

    rp = sub.add_parser("report", help="write LEADERBOARD.md and optionally refresh README blocks")
    rp.add_argument("run")
    rp.add_argument("--out", default=None)
    rp.add_argument("--readme", default=None)
    rp.set_defaults(func=cmd_report)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
