"""Render the README hero (light and dark) and the GitHub social-preview image from reference results.

    python tools/make_assets.py [results/reference-x86-1core]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "results/reference-x86-1core")
OUT = Path("docs/assets")
FAMS = {f.name for f in font_manager.fontManager.ttflist}
SANS = next((f for f in ("Inter", "Helvetica Neue", "Arial", "DejaVu Sans") if f in FAMS), "sans-serif")
DISPLAY = "Inter Display" if "Inter Display" in FAMS else SANS
THEMES = {
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#59636e", grid="#d1d9e0", panel="#f6f8fa",
                  CT="#1a7f37", CL="#bf8700", WT="#0969da", WL="#cf222e",
                  fam={"yolov8n": "#8250df", "yolo11n": "#0969da", "yolo11s": "#bc4c00", "yolov10n": "#1a7f37", "ADP": "#cf222e"}),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#9198a1", grid="#30363d", panel="#161b22",
                 CT="#3fb950", CL="#d29922", WT="#58a6ff", WL="#f85149",
                 fam={"yolov8n": "#bc8cff", "yolo11n": "#58a6ff", "yolo11s": "#ffa657", "yolov10n": "#3fb950", "ADP": "#ff7b72"}),
}
FAMILY = {"yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo11s": "YOLO11s", "yolov10n": "YOLOv10n", "ADP": "adaptive"}


def hero(theme, path, size=(16, 6.2), dpi=160, social=False):
    t = THEMES[theme]; k = size[0] / 16
    plt.rcParams.update({"font.family": SANS, "axes.edgecolor": t["grid"], "axes.labelcolor": t["fg"],
                         "xtick.color": t["muted"], "ytick.color": t["muted"], "text.color": t["fg"]})
    ps = pd.read_csv(RUN / "perception_summary.csv")
    clean = ps[ps.cond == "clean"]
    fig = plt.figure(figsize=size, dpi=dpi, facecolor=t["bg"])
    fig.text(0.045, 0.875, "JADE-Bench", fontsize=50 * k, fontweight="bold", family=DISPLAY, va="center")
    fig.text(0.047, 0.745, "Joint Accuracy–Deadline Evaluation\nfor compressed embedded perception",
             fontsize=17 * k, color=t["muted"], va="center", linespacing=1.35)
    # ---- four-outcome matrix with a measured example ----
    ex = clean[(clean.cfg == "yolo11s-int8-640") & (clean.load == "bursty")].iloc[0]
    share = {"CT": ex.TCR, "CL": ex.L - ex.O, "WT": ex.E - ex.O, "WL": ex.O}
    ax = fig.add_axes([0.045, 0.13, 0.40, 0.47]); ax.set_xlim(0, 2.32); ax.set_ylim(0, 2.25); ax.axis("off")
    ax.text(1.32 - 0.5, 2.16, "on time  (≤ D)", ha="center", fontsize=12 * k, color=t["muted"])
    ax.text(1.32 + 0.5, 2.16, "late  (> D)", ha="center", fontsize=12 * k, color=t["muted"])
    ax.text(0.26, 1.5, "correct", ha="center", va="center", fontsize=12 * k, color=t["muted"], rotation=90)
    ax.text(0.26, 0.5, "wrong", ha="center", va="center", fontsize=12 * k, color=t["muted"], rotation=90)
    tiles = [("CT", 0.82, 1.5, "correct & timely"), ("CL", 1.82, 1.5, "correct but late"),
             ("WT", 0.82, 0.5, "wrong but timely"), ("WL", 1.82, 0.5, "wrong & late")]
    for key, x, y, name in tiles:
        hl = key == "CT"
        ax.add_patch(FancyBboxPatch((x - 0.46, y - 0.44), 0.92, 0.88, boxstyle="round,pad=0,rounding_size=0.07",
                                    fc=t[key] if hl else t["panel"], ec=t[key], lw=2.2 * k, alpha=1.0))
        col = t["bg"] if hl else t[key]
        ax.text(x, y + 0.11, f"{share[key] * 100:.0f}%", ha="center", va="center", fontsize=30 * k, fontweight="bold",
                color=col, family=DISPLAY)
        ax.text(x, y - 0.24, f"{key} · {name}", ha="center", va="center", fontsize=10.5 * k, color=col)
    fig.text(0.047, 0.065, "Measured example: YOLO11s · INT8 · 640 on one CPU core under bursty load, D = 100 ms.\n"
             "Only the green cell is usable by a safety function.", fontsize=10.5 * k, color=t["muted"], va="center",
             linespacing=1.4)
    # ---- accuracy vs timely-correct rate ----
    a = fig.add_axes([0.565, 0.17, 0.405, 0.60], facecolor=t["bg"])
    idle = clean[clean.load == "idle"].set_index("cfg").AP50
    cont = clean[clean.load == "contended"].copy(); cont["AP_idle"] = cont.cfg.map(idle)
    for _, r in cont.iterrows():
        fam = "ADP" if r.adaptive else r.family
        mk = "D" if r.adaptive else "o"
        filled = r.adaptive or r.prec == "int8"
        a.scatter(r.AP_idle, r.TCR, s=(70 if not r.adaptive else 60) * k * k * 1.6, marker=mk,
                  facecolor=t["fam"][fam] if filled else t["bg"], edgecolor=t["fam"][fam], lw=1.8 * k, zorder=3)
    a.set_xlabel("AP50 — offline accuracy", fontsize=12 * k); a.set_ylabel("TCR @ 100 ms — under CPU contention", fontsize=12 * k)
    a.tick_params(labelsize=10 * k); a.set_xlim(0.28, 0.55); a.set_ylim(-0.04, 0.62)
    a.grid(True, color=t["grid"], lw=0.6 * k, alpha=0.7); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    best = cont.loc[cont.AP_idle.idxmax()]
    a.annotate("highest AP50,\nno timely output", xy=(best.AP_idle, best.TCR), xytext=(0.462, 0.17),
               fontsize=11 * k, color=t["fg"], ha="center",
               arrowprops=dict(arrowstyle="-|>", color=t["muted"], lw=1.2 * k, shrinkB=6))
    top = cont[cont.cfg == "yolov8n-int8-640"].iloc[0]
    a.annotate("INT8 nano models at 640 px\nstay inside the deadline", xy=(top.AP_idle, top.TCR), xytext=(0.355, 0.565),
               fontsize=11 * k, color=t["fg"], ha="center",
               arrowprops=dict(arrowstyle="-|>", color=t["muted"], lw=1.2 * k, shrinkB=6))
    fig.text(0.565, 0.895, "Accuracy alone misranks compressed models", fontsize=19 * k, fontweight="bold",
             family=DISPLAY, va="center")
    fig.text(0.565, 0.835, "27 execution configurations · KITTI pedestrians · one CPU core shared with a co-located task",
             fontsize=11 * k, color=t["muted"], va="center")
    hs = [plt.Line2D([], [], ls="", marker="o", ms=7 * k, mfc=t["fam"][f], mec=t["fam"][f]) for f in ("yolov8n", "yolo11n", "yolo11s", "yolov10n")]
    hs += [plt.Line2D([], [], ls="", marker="D", ms=6 * k, mfc=t["fam"]["ADP"], mec=t["fam"]["ADP"]),
           plt.Line2D([], [], ls="", marker="o", ms=7 * k, mfc=t["bg"], mec=t["muted"]),
           plt.Line2D([], [], ls="", marker="o", ms=7 * k, mfc=t["muted"], mec=t["muted"])]
    leg = a.legend(hs, ["YOLOv8n", "YOLO11n", "YOLO11s", "YOLOv10n", "adaptive", "FP32", "INT8"], ncol=7,
                   loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=10 * k,
                   handletextpad=0.25, columnspacing=1.0)
    for txt in leg.get_texts():
        txt.set_color(t["muted"])
    fig.savefig(path, facecolor=t["bg"], dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hero("light", OUT / "hero_light.png")
    hero("dark", OUT / "hero_dark.png")
    hero("light", OUT / "social_preview.png", size=(12.8, 6.4), dpi=100, social=True)
    print(sorted(p.name for p in OUT.iterdir()))
