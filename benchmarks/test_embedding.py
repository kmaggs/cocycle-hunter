"""Check the saved illustration without calling the estimators or reading private data."""

import json

import numpy as np

from .embedding import DIRECTORY, alignment, arc90, load
from .embedding_views import markup
from .example_views import half_inputs, inputs, interactive
from .one_example import variants
from .phase_metrics import TAU, circular_agreement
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
