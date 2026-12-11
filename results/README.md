# Results

| Result set | Platform | Runs | Leaderboard |
|:--|:--|:--:|:--|
| [`reference-x86-1core`](reference-x86-1core) | one core of an Intel Xeon (AVX-512 VNNI), ONNX Runtime CPU, one thread | 135 | [LEADERBOARD.md](reference-x86-1core/LEADERBOARD.md) |

Each result set is a JADE run directory (see [`docs/PROTOCOL.md`](../docs/PROTOCOL.md#8--log-format)): raw per-event and per-frame logs, summaries, the leaderboard, figures and a platform card. New platforms are added by pull request ([`docs/EXTENDING.md`](../docs/EXTENDING.md#submitting-results-for-a-new-platform)).

## Data license

The logs contain annotation-derived fields of the KITTI dataset (ground-truth boxes and attributes) and are therefore distributed under the KITTI terms, the [Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License](https://creativecommons.org/licenses/by-nc-sa/3.0/), for non-commercial research use. Application-layer outputs are derived from the JAAD annotations (MIT license). Please cite KITTI, JAAD and JADE-Bench when you use them.
