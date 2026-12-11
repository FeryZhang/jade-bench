# JADE protocol · specification v1.0

> **Status** stable · implemented by JADE-Bench 1.0 · reference implementation in [`jade/`](../jade)

JADE (Joint Accuracy–Deadline Evaluation) evaluates a perception component by the property its consumers depend on: each required output must be **correct** and must arrive **before its deadline**. This document fixes the event rules, timing rules, metrics, application-layer replay and log format, so that results from different models, platforms and laboratories are comparable.

## 1 · Terms

| Term | Definition |
|:--|:--|
| **Event** | One unit of required output that can be judged against ground truth and a deadline (e.g. one annotated pedestrian in one frame). |
| **Verdict** | Binary quality judgement of an event (`correct`). |
| **Latency ℓ** | Response time of the output that carries the event, measured from the moment the input is available in memory. |
| **Deadline D** | The time by which the consumer needs the output; an event is *timely* if ℓ ≤ D. |
| **Configuration** | An execution ladder: one level (fixed) or several levels from most accurate to cheapest (adaptive). A level is (model, precision, input size). |
| **Run** | One configuration measured under one input condition and one CPU-load condition. |

## 2 · Perception events (Track P)

1. **Event set.** Every annotated pedestrian of the KITTI validation split with a box height of at least 25 px is one event (906 events in 367 images). Cyclists, sitting persons and shorter pedestrians are *ignore regions*.
2. **Verdict.** An event is correct if a `person` detection with confidence ≥ 0.25 matches it with IoU ≥ 0.5 under greedy matching in descending confidence. A second detection on an already matched object and any detection with IoU ≥ 0.5 on an ignore region is ignored (neither credited nor penalised).
3. **Latency.** The timed path contains everything a deployed detector does per frame: letterboxing and normalisation, the network, box decoding and class-aware NMS (absent for NMS-free heads). All events of a frame share the frame latency. Matching and scoring happen outside the timed region. Each configuration processes eight warm-up frames before measurement; inference uses one intra-op thread in sequential mode.
4. **Frame events** (secondary view). A frame is correct when every evaluated object in it is detected.
5. **Strata.** An event is *hard* if it is *small* (height < 40 px), *occluded* (≥ 25% of its box covered by another annotated object) or *truncated* (within 2 px of the image border). All rates are reported for normal and hard events separately.

## 3 · Operating conditions

| Condition | Definition | Check |
|:--|:--|:--|
| **idle** | no co-located work | mean CPU share of the inference thread ≈ 1 |
| **contended** | a CPU-bound co-located process for the whole run | CPU share ≈ 0.5 |
| **bursty** | a co-located process alternating busy and sleep periods, each exponential with mean 1.5 s (seed 7) | CPU share between the two |
| **clean / night / blur** | original images · linear gain 0.35, gamma 1.4, Gaussian noise σ = 0.04 · 11-px horizontal motion kernel | deterministic per image |

The inference worker and the load generator are pinned to the same core (`pin_cpu`), so the conditions emulate the per-task budget of one core of an embedded multi-core processor. The per-frame CPU share (thread CPU time ÷ wall time) is logged and must be reported.

## 4 · Metrics

With error rate $`E = P(\text{wrong})`$, timeout rate $`L = P(\ell > D)`$ and overlap $`O = P(\text{wrong} \wedge \ell > D)`$:

```math
\begin{aligned}
P(\mathrm{CT}) &= \mathrm{TCR} = 1 - E - L + O, & P(\mathrm{CL}) &= L - O,\\
P(\mathrm{WT}) &= E - O, & P(\mathrm{WL}) &= O,\\
J &= \frac{O}{E + L - O}, & \lambda &= \frac{O}{E\,L},\\
\Delta &= \mathrm{TCR} - (1 - E)(1 - L) = O - E\,L, & P(\text{late} \mid \text{wrong}) &= O / E .
\end{aligned}
```

* **Reference deadline.** Summaries are reported at the deadline of the consuming function (100 ms in v1.0) and as a sweep TCR(D) on D = 10, 15, …, 400 ms.
* **Uncertainty.** 95% percentile intervals from 1,000 bootstrap resamples of *frames* (cluster bootstrap), because the events of one frame share its latency.
* **Offline accuracy.** AP50 is the 101-point interpolated average precision of person detections with confidence ≥ 0.01, with ignored detections removed; ties between equal scores are broken by the stored detection order (stable sort), and released AP files are stored in descending-score order, so AP50 is identical on every platform. It is reported for comparison, never as a substitute for TCR.
* **Ranking.** Leaderboards rank configurations by their worst-case TCR over the load conditions of the campaign.

## 5 · Adaptive execution

An adaptive configuration switches levels at run time. The reference controller steps down one level when the measured latency exceeds 0.9 D<sub>c</sub>, and steps up when the latency predicted for the next more accurate level — an exponentially weighted latency average scaled by the idle cost ratio of the two levels — stays below 0.75 D<sub>c</sub> for five consecutive frames (D<sub>c</sub> = 100 ms). The chosen level and input size are logged per frame, and adaptive configurations are always evaluated *in situ* under every load condition, because their error rate depends on the load.

## 6 · Application events (Track A)

* **Geometry.** For a forward camera, the lateral offset normalised by box height, $`u = (x_c - W/2)/h`$, is invariant to longitudinal distance; $`g = 1/h`$ is proportional to it. The conflict zone is $`|u| \le u_c`$ (u<sub>c</sub> = 1) with $`h \ge h_{\min}`$ (100 px at 1080 lines).
* **Reference events.** On the annotated future trajectory of every JAAD pedestrian, the conflict event is the first time the pedestrian stays in the zone for three consecutive annotated frames. Tracks whose event lies within their first second are excluded; tracks that never enter the zone are negatives.
* **Warning rule.** On every perception output, constant-velocity least squares over a 1 s window (≥ 4 observations spanning ≥ 0.3 s) predict the entry time τ = max(τ<sub>lat</sub>, τ<sub>lon</sub>); a warning is issued when τ ≤ 2 s and is time-stamped with the *output* time of the perception result.
* **Warning metrics.** Lead time Δt = t<sub>e</sub> − t<sub>w</sub>. **TCW** if Δt ≥ 1 s, *late* if −1 s ≤ Δt < 1 s, *miss* otherwise; a *false alarm* is any warning for a negative track. All thresholds are fixed on the oracle replay before any configuration is replayed.
* **Replay mechanics.** The stream runs at 30 Hz. A single worker takes the newest captured frame whenever it is free and consumes the next value of the configuration's measured latency/level trace (random start per clip). Detection is sampled from the configuration's measured outcome model P(detect ∣ h<sub>in</sub>, visibility), where h<sub>in</sub> = h·S/W is the height in network-input pixels, binned at 0, 10, 14, 18, 24, 32, 44, 60, 85 px and fitted by isotonic regression (non-decreasing in scale); fully occluded pedestrians are never detected. Detected boxes are perturbed by localisation residuals bootstrapped from matched detections of the same bin. Three replay seeds per run; the order in which event logs are pooled is their write order (`logs/MANIFEST.txt`, or the row order of the packed event log).

## 7 · Temporal resolution (Track R)

A timing conclusion cannot be finer than the annotation it is checked against. Every timing metric is reported together with its annotation period, and the warning metrics are recomputed with (a) reference events from 2 Hz keyframes and (b) keyframe-only replay, in which perception also runs on the 2 Hz stream.

## 8 · Log format

A **run directory** contains:

| Path | Content |
|:--|:--|
| `campaign.json` | protocol version, campaign configuration, execution ladders, event counts |
| `index.json` | evaluation images (relative paths), widths, heights, events per image |
| `platform.yaml` | platform card (processor, cores, runtime, threads, OS, load-condition check) |
| `logs/events__{condition}__{config}__{load}.csv.gz` | one row per event (fields below) |
| `logs/frames__{condition}__{config}__{load}.csv.gz` | one row per frame (fields below) |
| `logs/ap__{condition}__{config}__{load}.npz` | low-threshold person detections for AP50 (`s` scores, `t` status, `n_gt`) |
| `logs/MANIFEST.txt` | event logs in write order (canonical pooling order of the replay) |
| `logs/events.csv.gz` · `logs/frames.csv.gz` · `logs/ap.npz` | **packed layout** (`jade pack`): all runs in three files with leading `cond`, `cfg`, `load` columns; event rows keep the write order; AP arrays are keyed `{condition}__{config}__{load}__{s,t,n_gt}` |
| `run_log.txt` | wall-clock duration of every run |

`jade validate RUN` checks a run directory against this format, including the consistency of per-frame and per-event counts and latencies. A *minimal* JADE log for any other task only needs the fields `correct` and `lat_ms` (plus a cluster key such as the frame index for confidence intervals).

<!-- jade:begin log-format -->
**Event log fields**

| Field | Meaning |
|:--|:--|
| `img` | frame index within the run (cluster key for resampling) |
| `ped` | object index within the frame |
| `h` | ground-truth box height (px) |
| `occ` | largest fraction of the box covered by another annotated object |
| `trunc` | object truncated by the image border |
| `small` | object shorter than the small-object height (40 px) |
| `hard` | small, occluded (occ >= 0.25) or truncated |
| `correct` | matched by a detection with IoU >= 0.5 at the score threshold |
| `iou` | IoU of the matched detection (0 if unmatched) |
| `score` | confidence of the matched detection (0 if unmatched) |
| `gx1` | ground-truth box, left (px) |
| `gy1` | ground-truth box, top (px) |
| `gx2` | ground-truth box, right (px) |
| `gy2` | ground-truth box, bottom (px) |
| `dx1` | matched detection box, left (px; empty if unmatched) |
| `dy1` | matched detection box, top (px) |
| `dx2` | matched detection box, right (px) |
| `dy2` | matched detection box, bottom (px) |
| `lat_ms` | end-to-end latency of the frame that contains the event (ms) |
| `level` | execution level chosen by the policy (0 = most accurate) |
| `res` | network input size used for the frame (px) |

**Frame log fields**

| Field | Meaning |
|:--|:--|
| `img` | frame index within the run |
| `t_rel` | start of the frame relative to the start of the run (s) |
| `lat_ms` | end-to-end latency: pre-processing + inference + decoding/NMS (ms) |
| `pre_ms` | pre-processing time (ms) |
| `inf_ms` | network inference time (ms) |
| `post_ms` | decoding and NMS time (ms) |
| `cpu_share` | CPU time of the inference thread divided by wall time |
| `n_gt` | evaluated objects in the frame |
| `n_tp` | objects detected correctly |
| `n_fp` | false-positive person detections |
| `n_person` | person detections |
| `n_det` | detections of all classes |
| `level` | execution level |
| `res` | network input size (px) |
<!-- jade:end log-format -->

## 9 · Reporting checklist

A JADE result states:

- [ ] the platform card: processor, cores used, runtime and version, threads, operating system;
- [ ] the deadline D and why it is the consumer's deadline;
- [ ] the load envelope and the measured CPU share per condition;
- [ ] TCR with its 95% interval at D, together with E, L, O, J and λ;
- [ ] the curve TCR(D) over a deadline range that brackets the tail latencies;
- [ ] normal and hard strata;
- [ ] for application metrics, the annotation period of the reference events;
- [ ] the raw logs, so that every number can be recomputed.

## 10 · Versioning

A change of the event, verdict, timing or replay rules increments the protocol's major version; added metrics, strata or reports increment the minor version. Results state the protocol version they were produced with (`campaign.json`).
