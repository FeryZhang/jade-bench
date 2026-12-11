"""Score one released configuration with the JADE metrics (runs in a second, no hardware needed)."""
from pathlib import Path

import jade

RUN = Path(__file__).resolve().parents[1] / "results/reference-x86-1core"

ev = jade.load_events(RUN, "clean", "yolo11s-int8-640", "bursty")          # one row per pedestrian event
d = jade.decompose(ev.correct, ev.lat_ms, deadline=100)                    # four outcomes and coupling
ci = jade.bootstrap(ev.correct, ev.lat_ms, deadline=100, cluster=ev.img)   # frames resampled as clusters
print(jade.format_decomposition(d, ci))

sweep = jade.deadline_sweep(ev.correct, ev.lat_ms)                         # TCR(D) for D = 10 ... 400 ms
first = sweep[sweep.TCR >= 0.99 * sweep.TCR.max()].iloc[0]
print(f"\nTCR reaches 99% of its plateau ({sweep.TCR.max():.3f}) at D = {first.D:.0f} ms;"
      f" the recall-times-deadline-hit estimate would be {d.independent_tcr:.3f}.")
