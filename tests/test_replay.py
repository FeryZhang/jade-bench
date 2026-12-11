import numpy as np
import pytest

from jade import replay as R
from jade.datasets.jaad import load_tracks, parse_clip, save_tracks

XML = """<annotations><meta><task><size>60</size><original_size><width>1920</width><height>1080</height>
</original_size></task></meta>
<track label="pedestrian">
 <box frame="1" xtl="10.5" ytl="20.25" xbr="50.75" ybr="120.125" outside="0"><attribute name="id">0_1_2b</attribute>
  <attribute name="occlusion">part</attribute><attribute name="cross">crossing</attribute></box>
 <box frame="0" xtl="9.5" ytl="20.0" xbr="49.0" ybr="119.0" outside="0"><attribute name="id">0_1_2b</attribute>
  <attribute name="occlusion">none</attribute><attribute name="cross">not-crossing</attribute></box>
 <box frame="2" xtl="9.5" ytl="20.0" xbr="49.0" ybr="119.0" outside="1"><attribute name="id">0_1_2b</attribute></box>
</track>
<track label="ped"><box frame="3" xtl="1" ytl="2" xbr="3" ybr="40" outside="0"><attribute name="id">x</attribute></box></track>
<track label="car"><box frame="1" xtl="1" ytl="2" xbr="3" ybr="4" outside="0"/><box frame="2" xtl="1" ytl="2" xbr="3" ybr="4" outside="0"/></track>
</annotations>"""


def test_jaad_parse_and_roundtrip(tmp_path):
    f = tmp_path / "video_0001.xml"
    f.write_text(XML)
    clip = parse_clip(str(f))
    assert clip["vid"] == "video_0001" and (clip["W"], clip["H"], clip["n"]) == (1920, 1080, 60)
    assert len(clip["peds"]) == 1
    p = clip["peds"][0]
    assert p["frames"].tolist() == [0, 1] and p["occ"].tolist() == [0, 1] and p["cross"].tolist() == [0, 1]
    p.update(crossing=1, crossing_point=30)
    save_tracks([clip], tmp_path / "tracks")
    q = load_tracks(tmp_path / "tracks")[0]["peds"][0]
    for k in ("frames", "boxes", "occ", "cross"):
        assert np.array_equal(q[k], p[k]) and q[k].dtype == p[k].dtype
    assert (q["id"], q["label"], q["crossing"]) == ("0_1_2b", "pedestrian", 1)


def test_isotonic_fit_is_monotone_and_fills_empty_bins():
    fit = R.isotonic(np.array([0, 5, 2, 0, 9], float), np.array([0, 10, 10, 0, 10], float))
    assert np.all(np.diff(fit) >= -1e-12)
    assert fit.tolist() == pytest.approx([0.35, 0.35, 0.35, 0.625, 0.9])


def test_single_worker_schedule_takes_the_newest_frame():
    ks, to, _ = R.schedule(30, np.full(10, 0.05), np.zeros(10, int), np.random.default_rng(0), 1)
    assert np.all(np.diff(ks) > 0) and len(ks) < 30
    assert np.all(to >= ks / R.FPS + 0.05 - 1e-9)


def test_warning_for_an_approaching_pedestrian_only():
    t = np.arange(0, 3, 1 / 30)
    h = np.full_like(t, 300.0)
    tw = R.first_warning(t, t + 0.05, 3.0 - t, 1 / h, 100.0, 1)
    assert np.isfinite(tw) and tw < 1.0
    assert np.isnan(R.first_warning(t, t + 0.05, 3.0 + t, 1 / h, 100.0, 1))
