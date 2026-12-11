"""Paper figures of a JADE run directory (``jade figures RUN``)."""
from __future__ import annotations

import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

from .logstore import LogStore  # noqa: E402

W1 = 3.45  # IEEE single-column width (in)
LOADS = ["idle", "contended", "bursty"]
LL = {"idle": "I", "contended": "C", "bursty": "B"}
FAMC = {"yolov8n": "#8172b2", "yolo11n": "#4c72b0", "yolo11s": "#dd8452", "yolov10n": "#55a868", "ADP": "#c44e52"}
QC = [("correct & timely", "#4c9a5f"), ("correct & late", "#e6a23c"), ("wrong & timely", "#6d8fc9"),
      ("wrong & late", "#c0504d")]
SEL = ["yolo11n-fp32-640", "yolo11n-int8-640", "yolo11s-fp32-640", "yolo11s-int8-640", "yolov10n-int8-640",
       "ADP-11s-int8", "ADP-MS-int8"]


def _style():
    fams = {f.name for f in font_manager.fontManager.ttflist}
    serif = next((f for f in ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"] if f in fams), "serif")
    plt.rcParams.update({"font.family": "serif", "font.serif": [serif], "font.size": 7.5, "axes.labelsize": 7.5,
                         "axes.titlesize": 7.5, "legend.fontsize": 6.2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "lines.linewidth": 1.0, "axes.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "savefig.pad_inches": 0.02, "mathtext.fontset": "stix"})


def short(c):
    for a, b in [("yolov8n", "v8n"), ("yolo11n", "11n"), ("yolo11s", "11s"), ("yolov10n", "v10n")]:
        c = c.replace(a, b)
    return c


class Figures:
    def __init__(self, run_dir, out_dir=None):
        _style()
        self.run = Path(run_dir); self.logs = self.run / "logs"
        self.out = Path(out_dir) if out_dir else self.run / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.ps = pd.read_csv(self.run / "perception_summary.csv")

    def _save(self, fig, name):
        p = self.out / name
        fig.savefig(p); plt.close(fig)
        return p

    def protocol(self):
        fig, ax = plt.subplots(figsize=(W1, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis("off")
        lb = ["30 fps frame stream\n+ CPU load condition", "Compressed detector\n(model, precision, input, policy)",
              "Per-sample timestamped log\n(capture time, latency, match)", "Event outcome:\nCT | CL | WT | WL",
              "E, L, O, J, lift, TCR\nat deadline D"]
        rb = ["Outcome model P(det | h, vis)\n+ measured latency traces", "JAAD log replay\n(30 Hz trajectories)",
              "Tracking + constant-velocity\nzone-entry prediction", "Warning issued at\nmeasured output time",
              "TCW / late / miss / FA\n+ warning lead time"]
        ys = [6.35, 4.95, 3.55, 2.15, 0.75]

        def box(x, y, t, fc):
            ax.add_patch(FancyBboxPatch((x - 2.25, y - 0.56), 4.5, 1.12, boxstyle="round,pad=0.02,rounding_size=0.15",
                                        fc=fc, ec="0.3", lw=0.6))
            ax.text(x, y, t, ha="center", va="center", fontsize=5.9)
        for i, (a, b) in enumerate(zip(lb, rb)):
            box(2.4, ys[i], a, "#e8f0fb"); box(7.6, ys[i], b, "#fdf1e3")
            if i < 4:
                for x in (2.4, 7.6):
                    ax.annotate("", xy=(x, ys[i + 1] + 0.58), xytext=(x, ys[i] - 0.58),
                                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.25"))
        ax.annotate("", xy=(5.33, ys[0]), xytext=(4.67, ys[2]),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#b05000", connectionstyle="arc3,rad=-0.3"))
        ax.text(2.4, 7.18, "Perception layer (KITTI, measured)", ha="center", fontsize=6.4, weight="bold")
        ax.text(7.6, 7.18, "Application layer (JAAD, replayed)", ha="center", fontsize=6.4, weight="bold")
        return self._save(fig, "fig1_protocol.png")

    def quadrants(self):
        d = self.ps[self.ps.cond == "clean"]; rows = []
        for c in SEL:
            for ld in LOADS:
                r = d[(d.cfg == c) & (d.load == ld)]
                if len(r):
                    rows.append((f"{short(c)} ({LL[ld]})", r.iloc[0]))
        fig, ax = plt.subplots(figsize=(W1, 0.125 * len(rows) + 0.55)); y = np.arange(len(rows))[::-1]
        for yi, (_, r) in zip(y, rows):
            left = 0
            for (_, col), v in zip(QC, [1 - r.E - r.L + r.O, r.L - r.O, r.E - r.O, r.O]):
                ax.barh(yi, v, left=left, color=col, height=0.78, edgecolor="white", lw=0.3); left += v
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1)
        ax.set_xlabel("Fraction of pedestrian detection events (D = 100 ms)")
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in QC], [n for n, _ in QC], ncol=4, loc="lower center",
                  bbox_to_anchor=(0.45, 1.0), frameon=False, handlelength=0.9, columnspacing=0.6, fontsize=5.6)
        return self._save(fig, "fig2_quadrants.png")

    def latency(self):
        cf = ["yolo11n-int8-640", "yolo11n-fp32-640", "yolo11s-int8-640", "yolov10n-fp32-640", "ADP-11s-int8"]
        fig, axs = plt.subplots(1, 3, figsize=(W1, 1.45), sharey=True)
        store = LogStore(self.run)
        for ax, ld in zip(axs, LOADS):
            for c in cf:
                if store.has("clean", c, ld):
                    x = np.sort(store.frames("clean", c, ld).lat_ms.to_numpy())
                    ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=short(c), lw=0.9)
            ax.axvline(100, color="k", ls="--", lw=0.6); ax.set_xlim(0, 330); ax.set_title(ld, pad=2)
            ax.set_xlabel("Latency (ms)")
        axs[0].set_ylabel("CDF")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=5.6,
                   handlelength=1.2, columnspacing=0.7)
        return self._save(fig, "fig3_latency_cdf.png")

    def tcr_deadline(self):
        sw = pd.read_csv(self.run / "deadline_sweep.csv"); sw = sw[(sw.cond == "clean") & (sw.load == "bursty")]
        fig, ax = plt.subplots(figsize=(W1, 1.85))
        for c in SEL:
            s = sw[sw.cfg == c]
            if len(s):
                ax.plot(s.D, s.TCR, label=short(c), color=FAMC["ADP" if c.startswith("ADP") else c.split("-")[0]],
                        ls="--" if "int8" in c and not c.startswith("ADP") else ("-." if c.startswith("ADP-MS") else "-"))
        ax.axvline(100, color="k", ls=":", lw=0.6); ax.set_xlim(10, 400); ax.set_ylim(0, None)
        ax.set_xlabel("Deadline D (ms)"); ax.set_ylabel("TCR under bursty load"); ax.legend(ncol=2, frameon=False)
        return self._save(fig, "fig4_tcr_deadline.png")

    def hard_inputs(self):
        models = ["yolov8n", "yolo11n", "yolo11s", "yolov10n"]
        groups = [("clean", "fp32"), ("clean", "int8"), ("night", "fp32"), ("night", "int8"), ("blur", "fp32"), ("blur", "int8")]
        col = {"clean": "#4c72b0", "night": "#55a868", "blur": "#c44e52"}
        fig, ax = plt.subplots(figsize=(W1, 1.7)); w = 0.13
        for gi, (cond, prec) in enumerate(groups):
            vals = []
            for m in models:
                r = self.ps[(self.ps.cond == cond) & (self.ps.cfg == f"{m}-{prec}-640") & (self.ps.load == "idle")]
                vals.append(1 - r.E.iloc[0] if len(r) else np.nan)
            ax.bar(np.arange(len(models)) + (gi - 2.5) * w, vals, w, color=col[cond],
                   edgecolor="k" if prec == "int8" else "white", hatch="////" if prec == "int8" else None, lw=0.3,
                   label=f"{cond} {prec.upper()}")
        ax.set_xticks(range(len(models))); ax.set_xticklabels(["YOLOv8n", "YOLO11n", "YOLO11s", "YOLOv10n"])
        ax.set_ylabel("Recall (1 - E), 640 input"); ax.set_ylim(0, 0.8)
        ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.27), fontsize=5.8)
        return self._save(fig, "fig5_hard_inputs.png")

    def _app(self):
        return pd.read_csv(self.run / "app_summary.csv")

    def app_vs_tcr(self):
        app = self._app()
        m = self.ps[self.ps.cond == "clean"].merge(
            app[(app.cond == "clean") & (app.variant == "v30")][["cfg", "load", "TCW"]], on=["cfg", "load"])
        fig, ax = plt.subplots(figsize=(W1, 2.0)); mk = {"idle": "o", "contended": "s", "bursty": "^"}
        for _, r in m.iterrows():
            ax.scatter(r.TCR, r.TCW, marker=mk[r.load], color=FAMC.get(r.family, "k"), s=13, edgecolor="k", lw=0.2, zorder=3)
        t = kendalltau(m.TCR, m.TCW)[0]; t2 = kendalltau(m.AP50, m.TCW)[0]
        ax.text(0.03, 0.96, f"Kendall $\\tau$(TCR, TCW) = {t:.2f}\nKendall $\\tau$(AP50, TCW) = {t2:.2f}",
                transform=ax.transAxes, va="top", fontsize=6.2)
        h1 = [plt.Line2D([], [], marker=mk[ld], ls="", color="0.5", mec="k", mew=0.2, ms=4) for ld in LOADS]
        h2 = [plt.Line2D([], [], marker="o", ls="", color=c, mec="k", mew=0.2, ms=4) for c in FAMC.values()]
        ax.legend(h1 + h2, LOADS + ["YOLOv8n", "YOLO11n", "YOLO11s", "YOLOv10n", "adaptive"], ncol=2, frameon=False,
                  loc="lower right", fontsize=5.6)
        ax.set_xlabel("Perception TCR (object events, D = 100 ms)"); ax.set_ylabel("Timely-correct warning rate (TCW)")
        return self._save(fig, "fig6_app_vs_tcr.png")

    def lead(self):
        ld = pd.read_csv(self.run / "replay_leads.csv.gz"); ld = ld[ld.variant == "v30"]
        sel = [("-", "ORACLE", "-", "oracle (GT, no latency)"), ("clean", "yolo11n-int8-640", "idle", "11n-int8-640 (I)"),
               ("clean", "yolo11s-fp32-640", "idle", "11s-fp32-640 (I)"), ("clean", "yolo11s-fp32-640", "bursty", "11s-fp32-640 (B)"),
               ("clean", "ADP-11s-int8", "bursty", "ADP-11s-int8 (B)"), ("clean", "yolo11n-fp32-320", "idle", "11n-fp32-320 (I)")]
        fig, ax = plt.subplots(figsize=(W1, 1.75)); xs = np.linspace(-1, 5, 301)
        for cond, c, load, lab in sel:
            s = ld[(ld.cond == cond) & (ld.cfg == c) & (ld.load == load)]
            if not len(s):
                continue
            x = np.nan_to_num(s.lead.to_numpy(), nan=-99.0)
            ax.plot(xs, [(x >= v).mean() for v in xs], label=lab, color="k" if c == "ORACLE" else None,
                    ls=":" if c == "ORACLE" else "-")
        ax.axvline(1.0, color="k", ls="--", lw=0.6); ax.set_xlim(-1, 5); ax.set_ylim(0, 1)
        ax.set_xlabel("Warning lead time x (s)"); ax.set_ylabel("Fraction of events with lead >= x")
        ax.legend(frameon=False, fontsize=5.6, loc="upper right")
        return self._save(fig, "fig7_lead_coverage.png")

    def resolution(self):
        app = self._app()
        a = app[app.cond == "clean"].pivot_table(index=["cfg", "load"], columns="variant", values="TCW").dropna()
        fig, ax = plt.subplots(figsize=(W1, 1.95))
        ax.scatter(a.v30, a.gt2, s=10, color="#4c72b0", edgecolor="k", lw=0.2, label="2 Hz reference events", zorder=3)
        ax.scatter(a.v30, a.kf2, s=10, color="#dd8452", marker="^", edgecolor="k", lw=0.2, label="2 Hz keyframe-only replay", zorder=3)
        lo, hi = min(a.min().min(), 0.2), max(a.max().max(), 0.9); ax.plot([lo, hi], [lo, hi], "k--", lw=0.6)
        t1 = kendalltau(a.v30, a.gt2)[0]; t2 = kendalltau(a.v30, a.kf2)[0]
        ax.text(0.03, 0.96, f"$\\tau$(30 Hz, 2 Hz events) = {t1:.2f}\n$\\tau$(30 Hz, keyframe-only) = {t2:.2f}",
                transform=ax.transAxes, va="top", fontsize=6.2)
        ax.set_xlabel("TCW with 30 Hz annotations"); ax.set_ylabel("TCW with 2 Hz annotations")
        ax.legend(frameon=False, loc="center left", fontsize=5.8)
        return self._save(fig, "fig8_resolution.png")

    def all(self):
        made = []
        steps = [self.protocol, self.quadrants, self.latency, self.tcr_deadline, self.hard_inputs]
        if (self.run / "app_summary.csv").exists():
            steps += [self.app_vs_tcr, self.lead, self.resolution]
        for fn in steps:
            try:
                made.append(fn())
            except Exception:  # keep rendering the remaining figures
                traceback.print_exc()
        return made


def make_figures(run_dir, out_dir=None):
    return Figures(run_dir, out_dir).all()
