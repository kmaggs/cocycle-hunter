"""Deterministic checks of cohort selection and raw-count extraction with tiny fixtures."""

import numpy as np
import pandas as pd
import pytest

from .prostate import BATCHES, balanced_indices, gene_symbols, labels


def annotations(n=7):
    ids = [f"T{i:02d}_{b}_{lib}" for i, b in enumerate(BATCHES) for lib in (1, 2)]
    items = [(f"{k}_id-{j}", k, "Epi_Luminal_1") for k in ids for j in range(n)]
    items.extend(
        [
            ("T00_Unsorted_1_id-x", "T00_Unsorted_1", "Epi_Luminal_1"),
            ("T00_Epi_2_id-y", "T00_Epi_2", "Epi_Luminal_1"),
            ("T00_intact_2_id-z", "T00_intact_2", "Epi_Luminal_2Psca"),
        ]
    )
    return pd.DataFrame(items, columns=["sampleID", "batchID", "predType"])


def test_exact_libraries_and_balance():
    frame = annotations()
    selected = labels(frame)
    pd.testing.assert_frame_equal(selected, labels(frame.sample(frac=1, random_state=120)))
    assert len(selected) == 22 * 7
    idx = balanced_indices(selected, 49001, n=4)
    assert len(np.unique(idx)) == 22 * 4
    assert (selected.iloc[idx].groupby("batchID").size() == 4).all()
    assert np.array_equal(idx, balanced_indices(selected, 49001, n=4))
    assert not np.array_equal(idx, balanced_indices(selected, 49002, n=4))
    with pytest.raises(ValueError, match="Insufficient"):
        balanced_indices(selected, 49001, n=8)


def test_fail_on_annotation_mismatches():
    frame = annotations()
    with pytest.raises(ValueError, match="Nonunique"):
        labels(pd.concat([frame, frame.iloc[:1]]))
    with pytest.raises(ValueError, match="Incomplete"):
        labels(frame.iloc[7:])
    frame.loc[0, "sampleID"] = "T00_Epi_1_id-y"
    with pytest.raises(ValueError, match="disagree"):
        labels(frame)


def test_frozen_mapping():
    mapped, legacy, _ = gene_symbols()
    assert len(mapped) == len(set(mapped)) == 98
    assert len(legacy) == len(set(legacy)) == 29
    assert "Nkx3-1" in legacy
    assert set(legacy) < set(mapped)


def example_file(path, *, symbols=None, raw=None, indices=None):
    import h5py

    x = np.array([[1, 0, 0, 8], [1, 3, 0, 0], [0, 2, 1, 3], [2, 0, 4, 0], [2, 2, 1, 0]], dtype=np.int32)
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g["shape"] = x.T.shape
        g["features/name"] = np.asarray(symbols or ["W", "X", "Y", "Z"], dtype="S")
        g["features/id"] = np.array([b"1", b"2", b"3", b"4"])
        g["features/feature_type"] = np.array([b"Gene Expression"] * 4)
        g["features/genome"] = np.array([b"mm10"] * 4)
        g["barcodes"] = np.array([b"b", b"c", b"a", b"e", b"d"])
        g["indptr"] = np.r_[0, np.count_nonzero(x, axis=1).cumsum()]
        for name, values in [
            ("data", raw if raw is not None else x[x > 0].astype(float)),
            ("indices", indices if indices is not None else np.nonzero(x)[1].astype(np.int32)),
        ]:
            g.create_dataset(name, data=values, chunks=values.shape, compression="gzip", compression_opts=7)
    return x, pd.DataFrame({"sampleID": list("abcde")}), pd.DataFrame({"sampleID": list("dac")})


@pytest.mark.parametrize("batch", [1, 2, 4, 5, 512])
def test_extract_column_identity_and_depth(tmp_path, batch):
    from .geo_counts import extract

    path = tmp_path / "counts.h5"
    x, meta, selected = example_file(path)
    data, names, depth, detected, receipt = extract(path, meta, selected, ["Y", "missing", "X"], batch)
    expected = x[[4, 2, 1]]
    assert names == ["Y", "X"]
    np.testing.assert_array_equal(data, expected[:, [2, 1]])
    np.testing.assert_array_equal(depth, expected.sum(1))
    np.testing.assert_array_equal(detected, (expected > 0).sum(1))
    assert receipt["total_umi"] == x.sum() and receipt["selected_panel_umi"] == data.sum()


def test_ambiguous_and_invalid_counts(tmp_path):
    from .geo_counts import extract

    path = tmp_path / "counts.h5"
    x, meta, selected = example_file(path, symbols=["W", "X", "X", "Z"])
    with pytest.raises(ValueError, match="ambiguous"):
        extract(path, meta, selected, ["X"])
    values = x[x > 0].astype(float)
    values[-1] = 1.5
    example_file(path, raw=values)
    with pytest.raises(ValueError, match="integral"):
        extract(path, meta, selected, ["X"], batch=2)
    ids = np.nonzero(x)[1].astype(np.int32)
    ids[1] = ids[0]
    example_file(path, indices=ids)
    with pytest.raises(ValueError, match="duplicate"):
        extract(path, meta, selected, ["X"], batch=2)
    with pytest.raises(ValueError, match="identifiers"):
        extract(path, meta.iloc[1:], selected, ["X"])
    with pytest.raises(ValueError, match="Missing selected"):
        extract(path, meta, pd.DataFrame({"sampleID": ["oops"]}), ["X"])


def test_compressed_vector_matches_h5py(tmp_path):
    import h5py

    from .geo_counts import blocks

    x = np.random.default_rng(4).integers(0, 2**30, size=160241, dtype=np.int32)
    with h5py.File(tmp_path / "single.h5", "w") as f:
        f.create_dataset("x", data=x, chunks=x.shape, compression="gzip")
        f.create_dataset("other", data=x, chunks=(256,), compression="gzip", shuffle=True)
    with h5py.File(tmp_path / "single.h5") as f:
        read = np.concatenate(list(blocks(f["x"], [1, 10003, 150000, 237])))
        np.testing.assert_array_equal(read, f["x"][:])
        with pytest.raises(ValueError, match="single gzip"):
            list(blocks(f["other"], [len(x)]))
        with pytest.raises(ValueError, match="pointer"):
            list(blocks(f["x"], [len(x) - 1]))
