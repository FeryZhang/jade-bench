# `reference-x86-1core` · JADE-Bench v1.0 reference results

| | |
|:--|:--|
| **Processor** | Intel Xeon server processor (x86-64; AVX2, AVX-512F/BW, AVX-512 VNNI, AVX-VNNI, AMX-INT8), **one core** |
| **Runtime** | ONNX Runtime, CPU execution provider, graph optimisation `ORT_ENABLE_ALL`, 1 intra-op thread, sequential |
| **Emulates** | the per-task CPU budget of one core of an embedded multi-core SoC |
| **Load check** | mean CPU share of the inference thread: idle 0.989 · contended 0.512 · bursty 0.835 |
| **Campaign** | [`configs/jade_v1.yaml`](../../configs/jade_v1.yaml) · 135 runs · 906 KITTI pedestrian events per run · 122,310 events · 49,545 frames |
| **Replay** | JAAD at 30 Hz · 457 conflict events · 1,798 negatives · 3 seeds per run · 2 Hz variants on clean inputs |

**Leaderboard:** [LEADERBOARD.md](LEADERBOARD.md)

## Contents

| File | Content |
|:--|:--|
| `logs/events.csv.gz` · `logs/frames.csv.gz` · `logs/ap.npz` | all 135 runs, packed: 122,310 event rows, 49,545 frame rows, AP detections of 71 runs (read with `jade.load_events` or `jade metrics --run`) |
| `perception_summary.csv` | one row per run: four-outcome decomposition, coupling, strata, latency percentiles, CPU share, AP50, 95% intervals |
| `deadline_sweep.csv` | E, L, O, TCR and lift for D = 10…400 ms, every run |
| `replay_summary.csv` · `replay_leads.csv.gz` | warning metrics per run, seed and annotation variant · lead time of every conflict event |
| `app_summary.csv` | warning metrics averaged over seeds |
| `predictiveness.csv` · `tau_vs_deadline.csv` | Kendall τ between perception metrics and the warning outcome |
| `checks.json` | run, event and frame counts; load-independence check of fixed verdicts |
| `campaign.json` · `index.json` · `platform.yaml` · `run_log.txt` | campaign, evaluation index, platform card, run durations |
| `figures/` | the eight figures of the paper |

All summaries are recomputed from `logs/` with `make verify` (see [`docs/REPRODUCING.md`](../../docs/REPRODUCING.md)). Data terms: [`results/README.md`](../README.md#data-license).
