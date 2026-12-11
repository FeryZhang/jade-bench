# Reproducing the paper

JADE-Bench ships the complete per-event logs of the paper's 135 measured runs. Every table and figure is recomputed from these logs; nothing in the paper depends on numbers that are not in this repository.

## Level 1 · verify the published numbers (no hardware, no datasets)

```bash
pip install -e ".[plots]"
make verify          # = jade analyze ... --out runs/verify && python tools/check_reference.py runs/verify results/reference-x86-1core
```

Expected output:

```text
ok       perception_summary.csv      135 rows   max |recomputed - reference| = 0.0e+00
ok       deadline_sweep.csv        10665 rows   max |recomputed - reference| = 0.0e+00
ok       app_summary.csv             282 rows   max |recomputed - reference| = 0.0e+00
ok       predictiveness.csv            8 rows   max |recomputed - reference| = 0.0e+00
ok       tau_vs_deadline.csv          79 rows   max |recomputed - reference| = 0.0e+00
reference summaries reproduced from the released logs
```

The same check runs in continuous integration on every push.

## Level 2 · re-run the application layer (JAAD annotations only)

```bash
git clone --depth 1 https://github.com/ykotseruba/JAAD.git data/JAAD     # annotations only, ~300 MB
jade prepare-jaad --jaad data/JAAD --out data/jaad_tracks                   # 346 clips, 2,703 tracks, ~5 s
jade replay results/reference-x86-1core --tracks data/jaad_tracks --out runs/replay   # ~5 min on one core
python - <<'PY'
import pandas as pd
new = pd.read_csv("runs/replay/replay_summary.csv"); ref = pd.read_csv("results/reference-x86-1core/replay_summary.csv")
key = ["cond", "cfg", "load", "seed", "variant"]; m = new.merge(ref, on=key, suffixes=("", "_ref"))
print(len(m), "rows, max |TCW - TCW_ref| =", (m.TCW - m.TCW_ref).abs().max())
PY
```

The replay is a seeded Monte-Carlo simulation. Its result is deterministic given the seeds, the logs and the pooling order recorded in the logs (the row order of the packed `events.csv.gz`); the released summaries are reproduced to machine precision (≤ 1e-15).

## Level 3 · re-measure on your hardware

```bash
pip install -e ".[all,export]"
mkdir -p data && curl -L -o data/kitti.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip
unzip -q data/kitti.zip -d data/kitti                                       # images/{train,val}, labels/{train,val}
python tools/export_models.py --config configs/jade_v1.yaml --out models   # ONNX FP32 at 640 / 480 / 320
jade quantize --config configs/jade_v1.yaml --kitti data/kitti --models models   # INT8 static PTQ
jade bench    --config configs/jade_v1.yaml --kitti data/kitti --models models --out runs/my-platform --pack
jade replay   runs/my-platform --tracks data/jaad_tracks
jade analyze  runs/my-platform && jade report runs/my-platform && jade figures runs/my-platform
```

The campaign takes about 50 minutes on one core and is resumable: an interrupted `jade bench` continues with the first missing run. Latencies are platform-specific by design. On the same ONNX Runtime version and instruction set, the verdicts of fixed configurations are expected to be identical to the released ones (the reference run confirms that they are identical across load conditions).

## Where each paper artifact comes from

| Paper artifact | File in `results/reference-x86-1core/` | Produced by |
|:--|:--|:--|
| Table II · perception results at D = 100 ms | `perception_summary.csv` (`AP50`, `E`, `lat_p95`, `TCR`) | `jade analyze` |
| Table III · coupling of errors and timeouts | `perception_summary.csv` (`E`, `L`, `O`, `J`, `lift`, `pLW`, `pLC`, `gap`) | `jade analyze` |
| Table IV · warning results | `app_summary.csv` (variant `v30`) | `jade replay` → `jade analyze` |
| Table V · predictiveness of perception metrics | `predictiveness.csv`, `tau_vs_deadline.csv` | `jade analyze` |
| Fig. 1 · protocol overview | `figures/fig1_protocol.png` | `jade figures` |
| Fig. 2 · four-outcome decomposition | `figures/fig2_quadrants.png` | `jade figures` |
| Fig. 3 · latency distributions | `figures/fig3_latency_cdf.png` | `jade figures` |
| Fig. 4 · TCR versus deadline | `figures/fig4_tcr_deadline.png`, `deadline_sweep.csv` | `jade figures` |
| Fig. 5 · degraded inputs | `figures/fig5_hard_inputs.png` | `jade figures` |
| Fig. 6 · warning rate versus perception TCR | `figures/fig6_app_vs_tcr.png` | `jade figures` |
| Fig. 7 · warning lead-time coverage | `figures/fig7_lead_coverage.png`, `replay_leads.csv.gz` | `jade figures` |
| Fig. 8 · annotation-rate sensitivity | `figures/fig8_resolution.png` | `jade figures` |
| Load-condition check (CPU share) | `perception_summary.csv` (`cpu_share`) | `jade analyze` |
| Load-independence of fixed verdicts | `checks.json` | `jade analyze` |

## Determinism notes

* **Analysis** is fully deterministic. Bootstrap intervals (`*_lo`, `*_hi`) are seeded; their values can change only if a future NumPy release changes its random stream, which is why `tools/check_reference.py` skips them.
* **Replay** pools localisation residuals in the order in which the runs were written — the row order of the packed event log, or `logs/MANIFEST.txt` before packing; new campaigns record it automatically.
* **Measurement** produces new latencies on every machine — that is the point of a deadline benchmark. Report them with a platform card (`platform.yaml`).
