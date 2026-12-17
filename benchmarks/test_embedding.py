"""Check the saved illustration without calling the estimators or reading private data."""

import json

import numpy as np
import pandas as pd
import pytest

from .embedding import DIRECTORY, alignment, arc90, load
from .embedding_views import markup
from .example_views import half_inputs, inputs, interactive
from .one_example import variants
from .phase_metrics import TAU, circular_agreement
from .projection import polar, records
from .projection_views import interactive as projection_view
from .projection_views import mixed, mixed_table
from .storage import HERE


def test_short_arc_at_seam():
    x = np.deg2rad([0, 1, 2, 3, 4, 356, 357, 358, 359, 180])
    for rotation in (0, 0.1, 2.1, -3.3):
        np.testing.assert_allclose(arc90(x + rotation), 8)
    assert arc90(np.ones(10)) == 0


def test_recovery_up_to_global_orientation():
    x = np.array([0.5, 3.0, 3.4, 5.7, 5.9])
    phase = (1.7 - x) % TAU
    sign, shift = alignment(phase, x)
    assert sign == -1
    np.testing.assert_allclose(np.cos(sign * phase + shift - x), 1)


def check_viewer(name, rendered):
    """Verify markup and point labels, allowing last-bit differences in trig functions."""
    released = (HERE / "output" / name).read_text()
    marker = '<script type="application/json" id="data">'

    def split(html):
        start, rest = html.split(marker)
        payload, end = rest.split("</script>", 1)
        return start, json.loads(payload), end

    a, data, b = split(released)
    x, expected, y = split(rendered)
    assert (a, b) == (x, y)
    for key, case in expected["cases"].items():
        for field, item in case.items():
            if isinstance(item, dict):
                other = data["cases"][key][field]
                scores = other.pop("metrics")
                for metric, value in item.pop("metrics").items():
                    np.testing.assert_allclose(scores.pop(metric), value, rtol=1e-9, atol=1e-11)
                assert not scores
                for attr, tol in (("xyz", 2e-10), ("native", 2e-7), ("rank", 2e-7)):
                    np.testing.assert_allclose(other.pop(attr), item.pop(attr), rtol=0, atol=tol)
    assert data == expected


def test_example_assignments_and_shares():
    source = load()
    cyc = source["cycle"][0]
    derived = variants(cyc["ef"])
    for name, xyz, a, t, ids in inputs():
        if name in derived:
            rows, points = derived[name]
            np.testing.assert_allclose(xyz, points, atol=1e-12)
        else:
            rows = slice(None)
        np.testing.assert_array_equal(cyc["row_id"][rows], ids)
        np.testing.assert_array_equal(cyc["true"][rows], t)
        assert xyz.shape == (len(a), 3)
        assert np.isfinite(a).all() and np.isfinite(xyz).all()
    # HTML data are derived from the released arrays and round only display coordinates.
    check_viewer("synthetic-3d.html", markup(source))
    check_viewer("single-example.html", interactive())
    check_viewer("gene-count.html", interactive(genes=True))


def test_half_panel_scores():
    meta = json.loads((DIRECTORY / "half_panel.json").read_text())
    with np.load(DIRECTORY / "half_panel.npz") as saved:
        assert len(np.unique(saved["genes"])) == 150
        for name, xyz, a, t, ids in half_inputs():
            assert len(np.unique(ids)) == 3000
            assert xyz.shape == (3000, 3)
            record = meta["results"][name]
            np.testing.assert_allclose(arc90(a), record["arc90_deg"])
            for ranks, field in [(True, "rank"), (False, "native")]:
                np.testing.assert_allclose(circular_agreement(a, t, ranks=ranks), record[field])
            life = saved[name + "_lifetimes"]
            assert np.all(np.diff(life) <= 0)
            np.testing.assert_allclose(record["top_over_second"], life[0] / life[1])


def test_projection_comparisons():
    with pytest.raises(ValueError):
        polar(np.zeros((1, 3)))
    data, table = records()
    for name, rows in [("projection", table), ("mixed_projection", mixed_table())]:
        df = pd.read_csv(DIRECTORY / (name + ".csv"), float_precision="round_trip")
        pd.testing.assert_frame_equal(df, pd.DataFrame(rows), rtol=1e-10, atol=1e-10)
    for half in [False, True]:
        src, scores = mixed(half)
        for field in ("row_id", "true"):
            np.testing.assert_array_equal(src[field], data[field])
        for geom in ("pca", "pcmap"):
            xyz = src[geom + "_xyz"]
            phase = src[geom + "_polar"]
            np.testing.assert_allclose(np.angle(xyz[:, 0] + 1j * xyz[:, 1]), phase, atol=1e-12)
            for method in ("polar", "chunter"):
                key = geom + "_" + method
                record = scores[key]
                np.testing.assert_allclose(circular_agreement(src[key], src["true"]), record["agreement"])
                np.testing.assert_allclose(circular_agreement(src[key], src["true"], ranks=False), record["native"])
    marker = '<script type="application/json" id="data">'

    def parsed(text):
        return json.loads(text.split(marker)[1].split("</script>", 1)[0])

    page = parsed((HERE / "output/projection.html").read_text())
    computed = parsed(projection_view())
    assert page["cases"].keys() == computed["cases"].keys()
    for name, example in computed["cases"].items():
        release = page["cases"][name]
        assert example["id"] == release["id"]
        for mode in ("native", "rank"):
            for geom in ("pcmap", "pca"):
                actual = release[mode][geom]
                expected = example[mode][geom]
                for field in ("xyz", "chunter", "polar"):
                    np.testing.assert_allclose(actual[field], expected[field], atol=2e-7)
                for m in ("chunter", "polar"):
                    np.testing.assert_allclose(actual["metrics"][m], expected["metrics"][m])
                    if "gradient" in example:
                        np.testing.assert_allclose(actual["metrics"]["gain"][m], expected["metrics"]["gain"][m])
