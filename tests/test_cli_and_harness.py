import json

import numpy as np
import pandas as pd
import pytest

from jade.cli import main


def test_metrics_command(tmp_path, capsys):
    p = tmp_path / "log.csv"
    pd.DataFrame({"img": [0, 0, 1, 2], "correct": [True, False, True, True], "lat_ms": [40, 40, 130, 60]}).to_csv(p, index=False)
    main(["metrics", str(p), "--deadline", "100", "--cluster", "img", "--boot", "200"])
    out = capsys.readouterr().out
    assert "TCR" in out and "0.500" in out
    main(["metrics", str(p), "--json", "--boot", "0"])
    assert json.loads(capsys.readouterr().out)["TCR"] == pytest.approx(0.5)


def _toy_model(path, S, box):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    out = np.zeros((1, 84, 8), np.float32)
    out[0, :4, 0] = box
    out[0, 4, 0] = 0.9
    nodes = [helper.make_node("ReduceMean", ["images"], ["m"], axes=[1, 2, 3], keepdims=0),
             helper.make_node("Mul", ["m", "zero"], ["z"]), helper.make_node("Add", ["z", "head"], ["output0"])]
    graph = helper.make_graph(nodes, "toy", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, S, S])],
                              [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 8])],
                              initializer=[numpy_helper.from_array(out, "head"),
                                           numpy_helper.from_array(np.zeros(1, np.float32), "zero")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_campaign_end_to_end(tmp_path):
    pytest.importorskip("onnxruntime"); pytest.importorskip("onnx")
    cv2 = pytest.importorskip("cv2")
    from jade.analysis import perception
    from jade.harness import run_campaign
    from jade.schema import validate_run
    H, W, gt = 120, 360, (150.0, 30.0, 180.0, 100.0)
    for split in ("images/val", "labels/val"):
        (tmp_path / "kitti" / split).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"kitti/images/val/{i:06d}.png"), rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
        (tmp_path / f"kitti/labels/val/{i:06d}.txt").write_text(
            f"3 {(gt[0] + gt[2]) / 2 / W} {(gt[1] + gt[3]) / 2 / H} {(gt[2] - gt[0]) / W} {(gt[3] - gt[1]) / H}\n")
    (tmp_path / "models").mkdir()
    for S in (64, 32):
        r = min(S / H, S / W); top, left = (S - int(round(H * r))) // 2, (S - int(round(W * r))) // 2
        box = [(gt[0] + gt[2]) / 2 * r + left, (gt[1] + gt[3]) / 2 * r + top, (gt[2] - gt[0]) * r, (gt[3] - gt[1]) * r]
        _toy_model(tmp_path / f"models/toy_{S}_fp32.onnx", S, box)
    cfg = dict(protocol="1.0", name="toy", confidence=0.25, pin_cpu=None, dataset=dict(split="val"),
               models=["toy"], nms_free=[], precisions=["fp32"], input_sizes=[64],
               adaptive={"ADP-toy": [["toy", "fp32", 64], ["toy", "fp32", 32]]},
               campaign=[dict(condition="clean", configs="all", loads=["idle", "contended"])])
    out = run_campaign(cfg, tmp_path / "run", kitti_root=tmp_path / "kitti", model_dir=tmp_path / "models", log=lambda *_: None)
    assert validate_run(out) == []
    ev = pd.read_csv(out / "logs/events__clean__toy-fp32-64__idle.csv.gz")
    assert len(ev) == 3 and ev.correct.all() and (ev.iou > 0.95).all()
    ps, sw = perception(out, n_boot=50, log=lambda *_: None)
    assert len(ps) == 4 and set(ps.cfg) == {"toy-fp32-64", "ADP-toy"}
    assert (ps.E == 0).all() and len(sw) == 4 * 79
    from jade.logstore import pack
    pack(out)
    assert sorted(p.name for p in (out / "logs").iterdir()) == ["ap.npz", "events.csv.gz", "frames.csv.gz"]
    assert validate_run(out) == []
    ps2, _ = perception(out, out_dir=tmp_path / "packed", n_boot=50, log=lambda *_: None)
    key = ["cond", "cfg", "load"]
    pd.testing.assert_frame_equal(ps.sort_values(key).reset_index(drop=True), ps2.sort_values(key).reset_index(drop=True))
    main(["metrics", str(out / "logs/events.csv.gz"), "--run", "clean/toy-fp32-64/idle", "--boot", "0", "--json"])
