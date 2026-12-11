# Extending JADE-Bench

## A new detector

1. Export the network to a static ONNX graph named `models/{name}_{input}_{precision}.onnx` with the YOLO head output `[1, 4 + classes, anchors]` (or `[1, K, 6]` final detections for NMS-free heads).
2. Add `name` to `models:` in a campaign YAML; list it under `nms_free:` if it emits final detections.
3. Optionally quantize it with `jade quantize` (add its head index to `jade.quantize.HEAD_IDX`) or provide your own `{name}_{input}_int8.onnx`.

Other compression methods — pruning, distillation, mixed precision — need nothing special: supply the compressed ONNX graph under a new precision tag (e.g. `prune50`) and add that tag to `precisions:`.

## A new execution policy

Add a ladder under `adaptive:` in the campaign YAML, most accurate level first:

```yaml
adaptive:
  ADP-my-policy: [[yolo11s, int8, 640], [yolo11n, int8, 480], [yolo11n, int8, 320]]
```

The reference controller is `jade.controller.Controller`; a different policy only needs the same two members — `level` (read before each frame) and `update(latency_seconds)` (called after each frame).

## A new task, metric consumer or dataset

JADE's metrics need one row per event with a verdict and a latency:

```python
import jade
d = jade.decompose(correct, latency_ms, deadline=50)
ci = jade.bootstrap(correct, latency_ms, deadline=50, cluster=frame_id)
```

For a full measurement campaign on another detection dataset, write an adapter that returns, per image, a dict with `path`, `W`, `H`, `gt` (N × 4 boxes), `ign` (ignore boxes), `h`, `occ`, `trunc`, `small`, `hard` and `n_ped` — see `jade/datasets/kitti.py` — and pass it to the harness. For a new application task, follow `jade/replay.py`: define reference events on annotated trajectories, a decision rule, and time-stamp every decision with the output time taken from the measured latency trace.

## Submitting results for a new platform

1. Run the v1.0 campaign: `jade bench --config configs/jade_v1.yaml --out results/<platform-name> --pack` (`--pack` stores all runs in three files). Keep `pin_cpu` so that the inference worker and the load generator share one core, or document a different setting.
2. Replay and summarise: `jade replay results/<platform-name>`, `jade analyze results/<platform-name>`, `jade report results/<platform-name>`.
3. Add `results/<platform-name>/platform.yaml` (copy the reference card and edit it) and check `jade validate results/<platform-name>`.
4. Open a pull request with the run directory. Raw logs are required, so every number can be recomputed.

Recommended platform names: `<vendor>-<board>-<compute unit>`, e.g. `nvidia-orin-nano-cpu1`, `rpi5-cortexa76-1core`.

## Development

```bash
pip install -e ".[all]"
pytest                      # unit tests + an end-to-end campaign on a toy ONNX detector
make verify                 # released numbers are reproduced from the released logs
```
