<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_dark.png">
  <img alt="JADE-Bench: joint accuracy–deadline evaluation of compressed models for embedded perception" src="docs/assets/hero_light.png" width="100%">
</picture>

### Is the output right — *and* is it on time?

**JADE-Bench** scores compressed perception models the way a safety function consumes them:<br>
one time-stamped event at a time, judged on quality **and** on its deadline.

[![Code license](https://img.shields.io/badge/code-Apache--2.0-0969da.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/JADE%20protocol-v1.0-8250df)](docs/PROTOCOL.md)
[![Runtime](https://img.shields.io/badge/runtime-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![Events](https://img.shields.io/badge/time--stamped%20events-122%2C310-1a7f37)](results/reference-x86-1core)
[![Reproducibility](https://img.shields.io/badge/paper%20numbers-bit--exact%20from%20released%20logs-1a7f37)](docs/REPRODUCING.md)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](paper/JADE_paper.pdf)

[**Overview**](#overview) ·
[**Findings**](#key-findings) ·
[**Quickstart**](#quickstart) ·
[**Protocol**](#the-jade-protocol) ·
[**Leaderboard**](#leaderboard) ·
[**Reproduce**](#reproducing-the-paper) ·
[**Extend**](#extending-jade-bench) ·
[**Cite**](#citation)

</div>

---

## Overview

Embedded perception models are usually described by two numbers that are measured apart: an **offline accuracy** (mean average precision, computed frame by frame without a clock) and a **latency** (mean or tail, computed in a separate timing run). A pedestrian-warning function consumes neither number. It consumes *individual outputs* — and each output is either correct or not, and arrives either before the moment it is needed or after it.

Compression changes both properties at once. INT8 arithmetic, smaller backbones and lower input resolutions buy speed at the price of errors that concentrate on small, occluded and poorly lit objects; co-located tasks on a shared processor stretch latency precisely when the platform is busy; deadline-adaptive policies trade one failure for the other. **JADE (Joint Accuracy–Deadline Evaluation)** makes this trade visible. Every required output is logged as an *event* with a quality verdict and a measured response time, and every event falls into exactly one of four outcomes:

<div align="center">

|                         | **on time** · latency ≤ D | **late** · latency > D |
|:------------------------|:-------------------------:|:----------------------:|
| **correct**             | 🟩 **CT** — correct & timely<br><sub>the only output a safety function can use</sub> | 🟨 **CL** — correct but late |
| **wrong**               | 🟦 **WT** — wrong but timely | 🟥 **WL** — wrong & late |

</div>

Streaming perception [[7]](#references) and latency-constrained benchmarks fold time into a single accuracy score or treat it as a pass/fail constraint; JADE keeps the two failure modes separate at the level of individual events and measures how often they coincide. From these four cells JADE reports the error rate, the timeout rate, their overlap, a coupling lift that tests whether the two failure modes co-occur, and the **timely-correct rate (TCR)** — the share of outputs a downstream function can actually use. An application layer then replays **2,703 real pedestrian trajectories at 30 Hz** through the measured behaviour of each configuration, so warning misses, false alarms and warning lead times are computed at the *true output time* of every perception result.

<div align="center">

| **135** measured runs | **122,310** time-stamped events | **27** execution configurations | **3** input conditions | **3** CPU-load conditions | **2,703** replayed pedestrian tracks |
|:---:|:---:|:---:|:---:|:---:|:---:|

</div>

### Why it matters

In 2024, **7,080 pedestrians were killed** in traffic crashes in the United States — 18% of all traffic deaths ([IIHS analysis of NHTSA FARS data](https://www.iihs.org/topics/fatality-statistics/detail/pedestrians)). Driver-assistance and automated-driving functions that protect pedestrians run their perception on embedded processors under processing budgets on the order of 100 ms per cycle [[1]](#references), and they meet those budgets only with compressed networks. A model that looks accurate in an offline benchmark can deliver no usable output once its processor is shared — and no aggregate metric reveals it. JADE turns *"correct and on time"* into a measured, reportable and comparable quantity, and its per-event logs complement the analysis of perception performance limitations called for by safety-assurance frameworks such as ISO 21448 (SOTIF) and UL 4600.

---

## Key findings

> Reference platform: one core of an Intel Xeon (AVX-512 VNNI), ONNX Runtime, one inference thread · deadline D = 100 ms · KITTI pedestrians (906 events per run) · JAAD conflict warning (457 conflicts, 1,798 negatives).

**① Offline accuracy misranks compressed models.**
YOLO11s · FP32 · 640 has the highest AP50 of all 27 configurations (**0.523**) and a timely-correct rate of **0** — its 95th-percentile latency is 157 ms on an *idle* core. Under sustained CPU contention, all FP32 models at 640 px lose every timely output, while the INT8 nano models at 640 px keep **TCR = 0.48–0.51**.

**② INT8 is a deadline enabler, not only a speed-up.**
Static INT8 quantization cuts p95 latency by **1.6–2.1×** at 640 px for at most **0.021 AP50** — the difference between a TCR of 0 and of 0.51 under load. Its accuracy cost grows with input difficulty (mean error-rate increase 0.013 clean → 0.018 blur → **0.026 night**), and hard events (small, occluded or truncated) are missed at 0.63–0.69 versus 0.24–0.34 for normal ones.

**③ Errors and timeouts are nearly independent — until a policy adapts.**
For fixed configurations the coupling lift is **λ = 0.99–1.10** and the independence gap at most 0.02; only the NMS-based YOLOv8n · FP32 · 640 shows a detectable positive coupling (λ = 1.095, 95% CI 1.01–1.19). A deadline-adaptive ladder removes timeouts (L ≤ 2% under every load) but raises the error rate from **0.445 to 0.627** under contention: lateness is converted into error, invisibly to any offline accuracy figure.

**④ The joint metric predicts the downstream outcome; accuracy and latency alone do not.**
Across 81 configuration–load pairs, perception TCR at 100 ms predicts the timely-correct *warning* rate with **Kendall τ = 0.66**; AP50 reaches 0.19, recall 0.28 and latency percentiles 0.02–0.03. Predictive power peaks when the deadline matches the warning function's budget (D ≈ 95–100 ms).

**⑤ The annotation rate decides what can be concluded.**
Evaluating on 2 Hz keyframes instead of 30 Hz annotations collapses the configuration ranking (**τ = 0.32**) and hides the load effect (TCW spread across loads 0.004 instead of 0.077); 2 Hz event times alone inflate the warning rate by 0.061.

---

## Quickstart

```bash
git clone https://github.com/<your-account>/jade-bench.git && cd jade-bench
pip install -e .            # metrics, analysis, replay, reports (NumPy · pandas · SciPy · PyYAML)
pip install -e ".[all]"     # + measurement harness (ONNX Runtime · OpenCV), figures and tests
```

### 1 · Score any event log from the command line

```console
$ jade metrics results/reference-x86-1core/logs/events.csv.gz --run clean/yolo11s-int8-640/bursty --cluster img
JADE decomposition | 906 events | deadline D = 100 ms
  --------------------------------------------------------
  correct & timely   CT   0.352   [0.301, 0.405]   <- TCR
  correct but late   CL   0.205   [0.164, 0.247]
  wrong but timely   WT   0.262   [0.214, 0.311]
  wrong & late       WL   0.181   [0.133, 0.229]
  --------------------------------------------------------
  error rate         E    0.443   [0.400, 0.483]
  timeout rate       L    0.386   [0.311, 0.464]
  overlap ratio      J    0.279   [0.216, 0.340]
  coupling lift      λ    1.059   [0.940, 1.172]   (1 = independent)
  independence gap   Δ   +0.010   [-0.010, 0.029]
  95% CIs: percentile bootstrap, 1,000 resamples of 367 clusters of 'img'
```

`--run` selects one of the 135 runs stored in the packed log. Events of one frame share that frame's latency, so `--cluster` resamples whole frames when computing the confidence intervals. `jade sweep LOG` returns TCR(D) for D = 10…400 ms, and `--json` emits machine-readable output.

### 2 · Use the Python API

```python
import jade

ev = jade.load_events("results/reference-x86-1core", "clean", "yolo11s-int8-640", "bursty")

d = jade.decompose(ev.correct, ev.lat_ms, deadline=100)                   # CT/CL/WT/WL, E, L, O, J, λ, Δ
ci = jade.bootstrap(ev.correct, ev.lat_ms, deadline=100, cluster=ev.img)  # 95% intervals, frame clusters
sweep = jade.deadline_sweep(ev.correct, ev.lat_ms)                        # TCR(D) on 10…400 ms

print(f"TCR = {d.TCR:.3f}   lift = {d.lift:.2f}   recall × deadline-hit = {d.independent_tcr:.3f}")
```

### 3 · Bring your own model, task or platform

JADE needs nothing but one row per required output — a verdict and a latency. Detection, segmentation, tracking or planning: if it has a consumer and a deadline, it can be scored.

```text
frame,correct,lat_ms
0,True,41.7
0,False,41.7
1,True,118.2
```

```bash
jade metrics my_events.csv --cluster frame --deadline 50
```

See [`examples/custom_log.py`](examples/custom_log.py) for a complete example and [`docs/EXTENDING.md`](docs/EXTENDING.md) for new detectors, datasets and hardware.

---

## The JADE protocol

```mermaid
flowchart LR
    subgraph PL["Perception layer · measured on KITTI"]
        direction TB
        p1["30 fps frames + CPU load<br/>idle · contended · bursty"] --> p2["Compressed detector<br/>model · precision · input · policy"]
        p2 --> p3["Per-event time-stamped log<br/>verdict · latency · execution level"]
        p3 --> p4["Four outcomes CT · CL · WT · WL<br/>E · L · O · J · λ · TCR(D)"]
    end
    subgraph AL["Application layer · replayed on JAAD at 30 Hz"]
        direction TB
        a1["Outcome model P(detect ∣ scale, visibility)<br/>+ measured latency traces"] --> a2["Single-worker replay of<br/>2,703 pedestrian tracks"]
        a2 --> a3["Constant-velocity<br/>conflict-zone prediction"]
        a3 --> a4["Warnings at true output time<br/>TCW · late · miss · FA · lead time"]
    end
    p3 -- calibrates --> a1
```

**Events.** In the perception layer every annotated pedestrian in a frame is one event; it is *correct* if a person detection with confidence ≥ 0.25 matches it at IoU ≥ 0.5 (greedy, score-ordered; detections on ignore regions are neither credited nor penalised). Its latency is the end-to-end response time of its frame — pre-processing, inference, decoding and NMS — measured from the moment the frame is in memory.

**Outcomes and metrics.** With error rate $`E = P(\text{wrong})`$, timeout rate $`L = P(\ell > D)`$ and overlap $`O = P(\text{wrong} \wedge \ell > D)`$:

```math
\mathrm{TCR} \;=\; P(\text{correct} \wedge \ell \le D) \;=\; 1 - E - L + O
```

```math
J = \frac{O}{E + L - O}, \qquad \lambda = \frac{O}{E\,L}, \qquad \Delta = \mathrm{TCR} - (1-E)(1-L) = O - E\,L
```

| Symbol | Name | Reading |
|:--:|:--|:--|
| **TCR** | timely-correct rate | share of outputs a downstream function can use |
| $`E`$ | error rate | 1 − recall at the operating threshold |
| $`L`$ | timeout rate | deadline-miss rate |
| $`O`$ | overlap | events that fail on both dimensions |
| $`J`$ | overlap ratio | share of failed events that fail twice |
| $`\lambda`$ | coupling lift | 1 = independent · > 1 failures co-occur · < 1 failures avoid each other |
| $`\Delta`$ | independence gap | error made when TCR is estimated as *recall × deadline-hit rate* |

**Deadline sweeps and strata.** TCR(D) is reported on 10–400 ms because a ranking at one deadline does not transfer to another; every rate is stratified into normal and *hard* events (shorter than 40 px, ≥ 25% covered by another object, or truncated). Uncertainty is quantified by a cluster bootstrap over frames.

**Application layer.** On the annotated future trajectory of every JAAD pedestrian, the reference *conflict event* is the first time the pedestrian stays inside the ego corridor (lateral offset ≤ 1 body height, box height ≥ 100 px at 1080 lines) for three frames. A single perception worker takes the newest frame whenever it is free and consumes the measured latency trace of the configuration; detections are drawn from the configuration's measured outcome model, and a constant-velocity predictor warns when the predicted zone entry is ≤ 2 s away. A warning is **timely-correct (TCW)** with a lead time ≥ 1 s. All thresholds were fixed on the oracle replay before any configuration was replayed.

**Temporal resolution.** A timing conclusion cannot be finer than its reference annotation. JADE reports the annotation period with every timing metric and recomputes the warning metrics with 2 Hz reference events and with keyframe-only replay.

The complete specification — event rules, timing rules, log format, reporting checklist — is in [**`docs/PROTOCOL.md`**](docs/PROTOCOL.md).

---

## Benchmark design

| Factor | Levels |
|:--|:--|
| **Detectors** | YOLOv8n · YOLO11n · YOLO11s · YOLOv10n (NMS-free), COCO-pretrained [[2]](#references)[[3]](#references) |
| **Precision** | FP32 · INT8 static PTQ (QDQ, per-channel, 64 calibration images) |
| **Input size** | 640 · 480 · 320 px |
| **Execution** | 24 fixed configurations · 3 deadline-adaptive ladders |
| **Inputs** | clean · night (low light + sensor noise) · motion blur |
| **CPU load** | idle · sustained contention · bursty on/off |
| **Deadline** | D = 100 ms, swept 10–400 ms |

| Track | Question | Data |
|:--|:--|:--|
| **P** · perception | Which configurations deliver correct detections in time, under which load? | KITTI [[4]](#references) · 367 images · 906 pedestrian events · 135 runs |
| **A** · application | How do perception outcomes and latencies become warning misses, false alarms and lost lead time? | JAAD [[5]](#references) · 346 clips · 82,032 frames · 2,703 tracks |
| **R** · resolution | Do timing conclusions survive coarser annotations? | JAAD at 30 Hz vs. 2 Hz keyframes |

---

## Leaderboard

Reference platform **`reference-x86-1core`**: one core of an Intel Xeon (x86-64, AVX-512 VNNI, AMX-INT8), ONNX Runtime CPU execution provider, one intra-op thread — the per-task budget of one core of an embedded multi-core SoC. Configurations are ranked by their **worst case over the three CPU-load conditions**, because a deployed function must meet its deadline under the load it will actually see. Brackets are 95% cluster-bootstrap intervals. Full tables: [`LEADERBOARD.md`](results/reference-x86-1core/LEADERBOARD.md).

### Track P · timely-correct detection (KITTI pedestrians, D = 100 ms)

<!-- jade:begin perception -->
| # | Configuration | AP50 | Recall | p95 latency (ms)<br>idle · cont. · bursty | TCR<br>idle | TCR<br>contended | TCR<br>bursty | **Worst-case TCR**<br>[95% CI] |
|:-:|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 🥇 | YOLOv8n · INT8 · 640 | 0.481 | 0.515 | 36 · 74 · 71 | 0.515 | 0.512 | 0.515 | **0.512**<br><sub>[0.474, 0.555]</sub> |
| 🥈 | Adaptive · YOLO11n INT8 · 640→480→320 | 0.481 | 0.508 | 36 · 73 · 72 | 0.508 | 0.508 | 0.508 | **0.508**<br><sub>[0.470, 0.548]</sub> |
| 🥉 | YOLO11n · INT8 · 640 | 0.481 | 0.508 | 38 · 77 · 76 | 0.508 | 0.508 | 0.506 | **0.506**<br><sub>[0.469, 0.545]</sub> |
| 4 | YOLO11s · INT8 · 480 | 0.459 | 0.496 | 49 · 88 · 80 | 0.496 | 0.488 | 0.494 | **0.488**<br><sub>[0.450, 0.533]</sub> |
| 5 | YOLOv10n · INT8 · 640 | 0.500 | 0.491 | 38 · 78 · 73 | 0.491 | 0.483 | 0.491 | **0.483**<br><sub>[0.442, 0.529]</sub> |
| 6 | Adaptive · INT8 · YOLO11s-640→YOLO11n-640→480→320 | 0.502 | 0.558 | 74 · 78 · 76 | 0.557 | 0.471 | 0.494 | **0.471**<br><sub>[0.435, 0.510]</sub> |
| 7 | YOLO11n · FP32 · 480 | 0.452 | 0.454 | 34 · 69 · 66 | 0.454 | 0.454 | 0.454 | **0.454**<br><sub>[0.416, 0.496]</sub> |
| 8 | YOLOv8n · FP32 · 480 | 0.439 | 0.449 | 39 · 82 · 79 | 0.449 | 0.440 | 0.449 | **0.440**<br><sub>[0.404, 0.480]</sub> |
| 9 | YOLO11n · INT8 · 480 | 0.435 | 0.434 | 22 · 48 · 46 | 0.434 | 0.434 | 0.434 | **0.434**<br><sub>[0.397, 0.473]</sub> |
| 10 | YOLOv8n · INT8 · 480 | 0.425 | 0.426 | 20 · 40 · 40 | 0.426 | 0.426 | 0.426 | **0.426**<br><sub>[0.387, 0.466]</sub> |
<!-- jade:end perception -->

### Track A · pedestrian conflict warning (JAAD, 30 Hz replay)

TCW = share of conflict events warned at least 1 s in advance. Mean over three replay seeds (seed-to-seed standard deviation ≈ 0.01).

<!-- jade:begin application -->
| # | Configuration | TCW<br>idle | TCW<br>contended | TCW<br>bursty | **Worst-case TCW** | Miss<br>(idle) | False alarms<br>(idle) | Median lead<br>(idle, s) |
|:-:|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| – | *Oracle: annotated boxes, zero latency* | 0.790 | 0.790 | 0.790 | *0.790* | 0.000 | 0.186 | 1.67 |
| 🥇 | YOLOv8n · INT8 · 480 | 0.627 | 0.618 | 0.636 | **0.618** | 0.027 | 0.189 | 1.49 |
| 🥈 | YOLOv8n · INT8 · 640 | 0.660 | 0.605 | 0.648 | **0.605** | 0.017 | 0.241 | 1.55 |
| 🥉 | Adaptive · YOLO11s INT8 · 640→480→320 | 0.616 | 0.602 | 0.606 | **0.602** | 0.024 | 0.195 | 1.38 |
| 4 | YOLO11n · INT8 · 480 | 0.624 | 0.598 | 0.640 | **0.598** | 0.027 | 0.220 | 1.51 |
| 5 | Adaptive · INT8 · YOLO11s-640→YOLO11n-640→480→320 | 0.627 | 0.594 | 0.608 | **0.594** | 0.024 | 0.203 | 1.41 |
| 6 | YOLO11n · INT8 · 640 | 0.678 | 0.593 | 0.643 | **0.593** | 0.019 | 0.248 | 1.55 |
| 7 | YOLO11s · INT8 · 320 | 0.615 | 0.592 | 0.600 | **0.592** | 0.039 | 0.164 | 1.42 |
| 8 | YOLO11s · INT8 · 480 | 0.661 | 0.584 | 0.636 | **0.584** | 0.019 | 0.204 | 1.49 |
| 9 | Adaptive · YOLO11n INT8 · 640→480→320 | 0.671 | 0.583 | 0.647 | **0.583** | 0.021 | 0.245 | 1.55 |
| 10 | YOLOv10n · INT8 · 640 | 0.651 | 0.576 | 0.635 | **0.576** | 0.022 | 0.217 | 1.53 |
<!-- jade:end application -->

### Which perception metric predicts the warning outcome?

<!-- jade:begin predictiveness -->
| Perception metric | Kendall τ with warning TCW |
|:--|:-:|
| p95 latency (lower is better) | 0.02 |
| Mean latency (lower is better) | 0.03 |
| AP50 (offline accuracy) | 0.19 |
| Deadline-hit rate, 1 − L (D = 100 ms) | 0.22 |
| Recall, 1 − E | 0.28 |
| Frame-level TCR (D = 100 ms) | 0.63 |
| **Object-level TCR (D = 100 ms)** | **0.66** |
<!-- jade:end predictiveness -->

### Track R · does the conclusion survive a coarser annotation?

<!-- jade:begin resolution -->
| Annotation / evaluation rate | Ranking agreement with 30 Hz (Kendall τ) | Mean TCW shift | Mean TCW spread across loads |
|:--|:-:|:-:|:-:|
| 30 Hz events, 30 Hz perception (reference) | 1.00 | – | 0.077 |
| 2 Hz events, 30 Hz perception | 0.93 | +0.061 | – |
| 2 Hz events, 2 Hz keyframe-only perception | 0.32 | – | 0.004 |
<!-- jade:end resolution -->

<details>
<summary><b>Coupling of errors and timeouts</b> (runs with a non-trivial timeout rate)</summary>
<br>

<!-- jade:begin coupling -->
| Configuration (load) | E | L | O | Overlap J | Lift λ [95% CI] | P(late ∣ wrong) | P(late ∣ correct) | Gap Δ = O − E·L |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| YOLO11n · FP32 · 640 (bursty) | 0.476 | 0.325 | 0.153 | 0.237 | 0.994 [0.87, 1.11] | 0.323 | 0.326 | -0.001 |
| YOLO11s · FP32 · 480 (bursty) | 0.482 | 0.458 | 0.226 | 0.317 | 1.024 [0.93, 1.12] | 0.469 | 0.448 | +0.005 |
| YOLO11s · INT8 · 640 (bursty) | 0.443 | 0.386 | 0.181 | 0.279 | 1.059 [0.94, 1.17] | 0.409 | 0.368 | +0.010 |
| YOLOv10n · FP32 · 640 (bursty) | 0.503 | 0.328 | 0.166 | 0.249 | 1.003 [0.90, 1.12] | 0.329 | 0.327 | +0.001 |
| YOLOv8n · FP32 · 640 (bursty) | 0.468 | 0.439 | 0.225 | 0.330 | 1.095 [1.01, 1.19] | 0.481 | 0.402 | +0.020 |
| Adaptive · YOLO11s INT8 · 640→480→320 (bursty) | 0.492 | 0.018 | 0.010 | 0.020 | 1.143 [0.00, 1.76] | 0.020 | 0.015 | +0.001 |
| Adaptive · YOLO11s INT8 · 640→480→320 (contended) | 0.627 | 0.002 | 0.001 | 0.002 | 0.798 [0.00, 1.66] | 0.002 | 0.003 | +0.000 |
| Adaptive · INT8 · YOLO11s-640→YOLO11n-640→480→320 (bursty) | 0.499 | 0.011 | 0.004 | 0.009 | 0.802 [0.00, 1.37] | 0.009 | 0.013 | -0.001 |
| Adaptive · INT8 · YOLO11s-640→YOLO11n-640→480→320 (contended) | 0.526 | 0.003 | 0.001 | 0.002 | 0.633 [0.00, 1.92] | 0.002 | 0.005 | -0.001 |
<!-- jade:end coupling -->

</details>

<details>
<summary><b>Degraded inputs</b> (night: gain 0.35, gamma 1.4, sensor noise σ = 0.04 · blur: 11-px motion kernel)</summary>
<br>

<!-- jade:begin robustness -->
| Configuration | Recall<br>clean | Recall<br>night | Recall<br>blur | TCR bursty<br>clean | TCR bursty<br>night |
|:--|:-:|:-:|:-:|:-:|:-:|
| YOLO11n · INT8 · 640 | 0.508 | 0.306 | 0.349 | 0.506 | 0.306 |
| Adaptive · INT8 · YOLO11s-640→YOLO11n-640→480→320 | 0.558 | 0.310 | 0.366 | 0.494 | 0.294 |
| YOLOv8n · INT8 · 640 | 0.515 | 0.289 | 0.354 | 0.515 | 0.289 |
| YOLOv10n · INT8 · 640 | 0.491 | 0.285 | 0.305 | 0.491 | 0.285 |
| Adaptive · YOLO11s INT8 · 640→480→320 | 0.555 | 0.321 | 0.347 | 0.500 | 0.264 |
| YOLO11s · INT8 · 640 | 0.557 | 0.371 | 0.390 | 0.352 | 0.236 |
| YOLO11s · FP32 · 320 | 0.418 | 0.221 | 0.294 | 0.418 | 0.221 |
| YOLO11n · FP32 · 640 | 0.524 | 0.320 | 0.366 | 0.353 | 0.214 |
| YOLOv10n · FP32 · 640 | 0.497 | 0.298 | 0.332 | 0.334 | 0.210 |
| YOLOv8n · FP32 · 640 | 0.532 | 0.333 | 0.363 | 0.318 | 0.206 |
| YOLO11s · INT8 · 320 | 0.372 | 0.185 | 0.272 | 0.372 | 0.185 |
| YOLO11n · FP32 · 320 | 0.287 | 0.146 | 0.223 | 0.287 | 0.146 |
| YOLOv8n · FP32 · 320 | 0.284 | 0.140 | 0.220 | 0.284 | 0.140 |
| YOLO11n · INT8 · 320 | 0.278 | 0.125 | 0.212 | 0.278 | 0.125 |
| YOLOv10n · FP32 · 320 | 0.252 | 0.115 | 0.214 | 0.252 | 0.115 |
| YOLOv8n · INT8 · 320 | 0.273 | 0.113 | 0.194 | 0.273 | 0.113 |
| YOLOv10n · INT8 · 320 | 0.219 | 0.079 | 0.188 | 0.219 | 0.079 |
| YOLO11s · FP32 · 640 | 0.571 | 0.402 | 0.409 | 0.000 | 0.000 |
<!-- jade:end robustness -->

</details>

<details>
<summary><b>Submit a result</b></summary>
<br>

Run the v1.0 campaign on your hardware, then open a pull request that adds `results/<platform-name>/` with the run directory, a `platform.yaml` card and the generated `LEADERBOARD.md`:

```bash
jade bench   --config configs/jade_v1.yaml --out results/<platform-name> --pack
jade validate results/<platform-name>
jade replay  results/<platform-name> --tracks data/jaad_tracks
jade analyze results/<platform-name> && jade report results/<platform-name>
```

Results are accepted when `jade validate` passes and the run directory contains the raw logs, so every number can be recomputed by anyone. Details in [`docs/EXTENDING.md`](docs/EXTENDING.md#submitting-results-for-a-new-platform).

</details>

---

## Figures

<table>
<tr>
<td width="50%"><img src="results/reference-x86-1core/figures/fig2_quadrants.png" alt="Four-outcome decomposition"><br><sub><b>Four-outcome decomposition</b> of 906 detection events for selected configurations under idle (I), contended (C) and bursty (B) load.</sub></td>
<td width="50%"><img src="results/reference-x86-1core/figures/fig4_tcr_deadline.png" alt="TCR versus deadline"><br><sub><b>TCR(D) under bursty load.</b> Each curve saturates at the configuration's recall once D exceeds its tail latency; rankings change with the deadline.</sub></td>
</tr>
<tr>
<td width="50%"><img src="results/reference-x86-1core/figures/fig6_app_vs_tcr.png" alt="Warning rate versus perception TCR"><br><sub><b>Warning outcome versus perception TCR</b> for 81 configuration–load pairs (Kendall τ = 0.66; AP50: τ = 0.19).</sub></td>
<td width="50%"><img src="results/reference-x86-1core/figures/fig7_lead_coverage.png" alt="Warning lead-time coverage"><br><sub><b>Warning lead-time coverage</b>: fraction of conflict events warned at least x seconds ahead; dashed line = 1 s requirement.</sub></td>
</tr>
<tr>
<td width="50%"><img src="results/reference-x86-1core/figures/fig3_latency_cdf.png" alt="Latency distributions"><br><sub><b>End-to-end latency distributions</b> under the three load conditions; dashed line = 100 ms.</sub></td>
<td width="50%"><img src="results/reference-x86-1core/figures/fig8_resolution.png" alt="Annotation-rate sensitivity"><br><sub><b>Annotation-rate sensitivity</b>: warning rate with 2 Hz versus 30 Hz annotations.</sub></td>
</tr>
</table>

---

## Reproducing the paper

Every table and figure of the paper is regenerated from the released logs, **bit for bit**: the perception summaries, the 79-point deadline sweeps, the Kendall-τ analysis and the Monte-Carlo warning replay all match the published values to machine precision, and CI re-checks this on every push.

| Goal | Command | Needs | Time on one core |
|:--|:--|:--|:--:|
| Verify the paper numbers from the released logs | `make verify` | nothing | < 1 min |
| Re-run the application layer | `jade prepare-jaad` → `jade replay` | JAAD annotations (`git clone`, 300 MB) | ≈ 5 min |
| Regenerate leaderboard and figures | `make report figures` | nothing | < 1 min |
| Re-measure on your own hardware | `tools/export_models.py` → `jade quantize` → `jade bench` | KITTI (390 MB) · Ultralytics | ≈ 50 min |

Step-by-step instructions, the mapping from paper artifacts to files, and the determinism guarantees are in [**`docs/REPRODUCING.md`**](docs/REPRODUCING.md).

---

## Extending JADE-Bench

- **A new detector** — export it to `models/{name}_{size}_{precision}.onnx` and list it in a campaign YAML; NMS-free heads are declared under `nms_free`.
- **A new platform** — run the v1.0 campaign on the board (pinning the worker and the load generator to one core is built in) and submit the run directory.
- **A new policy** — add an execution ladder under `adaptive:`; the controller and the logging come for free.
- **A new task or dataset** — write an adapter that produces events with a verdict and a latency; every metric, sweep, interval and report works unchanged.

See [`docs/EXTENDING.md`](docs/EXTENDING.md).

---

## Repository layout

```text
jade-bench/
├── jade/                         Python package · `pip install -e .` · `jade --help`
│   ├── metrics.py                four-outcome decomposition, coupling, deadline sweeps, cluster bootstrap, AP
│   ├── schema.py                 JADE log format v1.0 and run-directory validator
│   ├── harness.py                time-stamped measurement campaigns (resumable)
│   ├── detector.py               ONNX Runtime detector with stage-level timing
│   ├── quantize.py               INT8 static PTQ (QDQ, per-channel, FP32 head post-processing)
│   ├── controller.py             deadline-aware adaptive ladder controller
│   ├── loads.py                  idle · contended · bursty co-located CPU load
│   ├── corruptions.py            night and motion-blur input conditions
│   ├── matching.py               IoU event matching with ignore regions
│   ├── campaign.py               campaign YAML → execution plan
│   ├── analysis.py               perception- and application-level summaries
│   ├── replay.py                 JAAD 30 Hz pedestrian conflict-warning replay
│   ├── report.py · figures.py    leaderboards, README blocks, paper figures
│   ├── cli.py                    command-line interface
│   └── datasets/                 KITTI and JAAD adapters
├── configs/                      jade_v1.yaml (paper campaign) · smoke.yaml · replay_pedestrian_warning.yaml
├── results/reference-x86-1core/  released logs (135 runs in 3 files), summaries, LEADERBOARD.md, figures, platform card
├── docs/                         PROTOCOL.md · REPRODUCING.md · EXTENDING.md · assets/
├── tools/                        export_models.py · check_reference.py · make_assets.py
├── examples/                     quickstart.py · custom_log.py
├── tests/                        unit tests + an end-to-end campaign on a toy ONNX detector
└── paper/JADE_paper.pdf          the accompanying paper
```

---

## Roadmap

- [x] JADE protocol v1.0, log format and validator
- [x] Reference campaign on a single CPU core with released per-event logs
- [x] Application layer: 30 Hz pedestrian conflict-warning replay on JAAD
- [ ] Reference runs on ARM embedded boards and on NPU / GPU accelerators
- [ ] Adapters for nuScenes [[6]](#references) and PIE with annotation-rate-aware event matching
- [ ] Segmentation, tracking and occupancy events
- [ ] Closed-loop evaluation in simulation with the measured outcome and latency models

---

## Citation

If you use JADE-Bench, its protocol or its released logs, please cite:

```bibtex
@misc{zhang2026jade,
  title  = {Joint Accuracy and Deadline Evaluation of Compressed Models for Embedded Perception},
  author = {Zhang, Fengyuan and Guo, Zixuan},
  year   = {2026},
  note   = {Manuscript. Benchmark and released logs: JADE-Bench v1.0}
}

@software{zhang2026jadebench,
  title   = {{JADE-Bench}: Joint Accuracy--Deadline Evaluation of Compressed Models for Embedded Perception},
  author  = {Zhang, Fengyuan and Guo, Zixuan},
  year    = {2026},
  version = {1.0.0},
  license = {Apache-2.0}
}
```

GitHub's **"Cite this repository"** button reads [`CITATION.cff`](CITATION.cff).

---

## License and data terms

- **Code** — [Apache License 2.0](LICENSE).
- **Released logs** (`results/`) contain annotation-derived fields of KITTI and are distributed under the KITTI terms, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), for non-commercial research use; see [`results/README.md`](results/README.md).
- **Datasets** are not redistributed. KITTI © its authors (CC BY-NC-SA 3.0); JAAD annotations © their authors (MIT). Download instructions: [`data/README.md`](data/README.md).
- **Models** are not redistributed. The detectors are exported locally from Ultralytics releases (AGPL-3.0) by the optional [`tools/export_models.py`](tools/export_models.py).

## Acknowledgements

JADE-Bench builds on the KITTI Vision Benchmark Suite, the JAAD dataset, the Ultralytics YOLO releases, YOLOv10 and ONNX Runtime. We thank their authors for making them openly available.

## References

1. S.-C. Lin *et al.*, "The architectural implications of autonomous driving: Constraints and acceleration," *ASPLOS*, 2018.
2. G. Jocher, J. Qiu *et al.*, *Ultralytics YOLOv8 / YOLO11*, 2023–2024. <https://github.com/ultralytics/ultralytics>
3. A. Wang *et al.*, "YOLOv10: Real-time end-to-end object detection," *NeurIPS*, 2024.
4. A. Geiger, P. Lenz and R. Urtasun, "Are we ready for autonomous driving? The KITTI vision benchmark suite," *CVPR*, 2012.
5. A. Rasouli, I. Kotseruba and J. K. Tsotsos, "Are they going to cross? A benchmark dataset and baseline for pedestrian crosswalk behavior," *ICCV Workshops*, 2017.
6. H. Caesar *et al.*, "nuScenes: A multimodal dataset for autonomous driving," *CVPR*, 2020.
7. M. Li, Y.-X. Wang and D. Ramanan, "Towards streaming perception," *ECCV*, 2020.

## Contact

**Fengyuan Zhang** (corresponding author) · New York University · [fz2240@nyu.edu](mailto:fz2240@nyu.edu)<br>
**Zixuan Guo** · New York University

<div align="center"><sub>JADE-Bench v1.0 · protocol v1.0 · correct <i>and</i> on time</sub></div>
