"""Synthetic N1 oracles for rank distance, histogram transport and fold isolation."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold

from smart_maintenance.experiments.aps_density import DensityFeatures

_GROUPS = ("ag", "ay", "az", "ba", "cn", "cs", "ee")
_FIRST = [f"{group}_000" for group in _GROUPS]
_LAST = [f"{group}_009" for group in _GROUPS]
_STATS = ("nearest_positive", "nearest_negative", "gap", "positive_20", "positive_100")
_RAW = [f"density__raw_{name}" for name in _STATS]
_SHAPE = [f"density__shape_{name}" for name in _STATS]


def _frame(size: int) -> pd.DataFrame:
    columns = [f"{group}_{i:03d}" for group in _GROUPS for i in range(10)]
    result = pd.DataFrame(0.0, index=range(size), columns=columns)
    result.loc[:, _FIRST] = 1.0
    return result


def _assert_distances(actual, expected) -> None:
    # Allow roundoff from summing nine CDF coordinates and cancelling missing mass.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True)


def test_midrank_schema_and_persistence_after_failed_refit(tmp_path: Path) -> None:
    train = _frame(4).assign(signal=[10, 10, 20, 40])
    query = _frame(1).assign(signal=15).rename(index={0: 81})
    model = DensityFeatures()
    with pytest.raises(NotFittedError):
        model.transform(query)
    model.fit(train, np.array([0, 1, 0, 1]))
    # Empirical midranks are 1/4, 1/4, 5/8, 7/8. The unseen query has rank 1/2.
    expected = pd.DataFrame(
        [[1 / 4, 1 / 8, -1 / 8, 0.5, 0.5, 0, 0, 0, 0.5, 0.5]],
        index=query.index,
        columns=[*_RAW, *_SHAPE],
        dtype=float,
    )
    assert model.get_feature_names_out().tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(model.transform(query), expected, check_exact=True)
    path = tmp_path / "density.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    with pytest.raises(ValueError, match="signal"):
        restored.transform(query.drop(columns="signal"))
    with pytest.raises(ValueError, match="负计数"):
        restored.fit_transform(train.assign(ag_000=-1, other=1), np.array([1, 0, 1, 0]))
    pd.testing.assert_frame_equal(
        restored.transform(query.iloc[:, ::-1]), expected, check_exact=True
    )


def test_raw_requires_two_of_three_varying_fields_and_only_counts_shared_values() -> None:
    train = _frame(4).assign(a=[0, 2, np.nan, 4], b=[0, np.nan, 2, 4], c=[0, 1, 2, np.nan])
    query = _frame(3).assign(a=[0, np.nan, np.nan], b=[0, 0, np.nan], c=[np.nan, 0, 0])
    raw = DensityFeatures().fit(train, np.array([0, 1, 1, 0])).transform(query)[_RAW]
    # Only rows 0 and 3 share a,b. Both are negative. Rows 0 and 2 share b,c,
    # and the positive row differs by 1/3 and 2/3 on those two fields.
    _assert_distances(raw.iloc[0], [np.nan, 0, np.nan, 0, 0])
    _assert_distances(raw.iloc[1], [0.5, 0, -0.5, 0.5, 0.5])
    assert raw.iloc[2].isna().all()


def test_shape_transport_requires_four_jointly_valid_groups() -> None:
    train = _frame(3)
    train.loc[0, ["ag_000", *_FIRST[4:]]] = 0.0
    train.loc[0, "ag_001"] = 2.0
    train.loc[1, _FIRST] = 0.0
    train.loc[1, _LAST] = 3.0
    train.loc[2, _LAST[3:]] = np.nan
    query = _frame(3) * 7
    query.loc[1, _LAST[:3]] = np.nan
    query.loc[2, _FIRST[3:]] = 0.0
    shape = DensityFeatures().fit(train, np.array([0, 1, 1])).transform(query)[_SHAPE]
    # The negative needs one bin move in one of four groups. The eligible
    # positive moves nine bins everywhere. The incomplete near-copy is excluded.
    _assert_distances(shape.iloc[0], [1, 1 / 36, -35 / 36, 0.5, 0.5])
    _assert_distances(shape.iloc[1], [1, np.nan, np.nan, 1, 1])
    assert shape.iloc[2].isna().all()
    empty = _frame(3) * np.nan
    assert DensityFeatures().fit_transform(empty, np.array([0, 1, 1])).isna().all().all()


def test_row_id_breaks_both_cutoff_ties_across_reference_and_query_blocks() -> None:
    train = _frame(2050).assign(signal=np.repeat([0, 2], 1025))
    labels = pd.Series(0, index=train.index)
    labels.loc[[0, 19, 21, 99, 101, 2049]] = 1
    query = _frame(97).assign(signal=1)
    query.loc[96, "signal"] = 2
    model = DensityFeatures().fit(train.iloc[::-1], labels.iloc[::-1])
    result = model.transform(query)
    # Ties select ids 0..19 and 0..99 despite reversed input. For the final
    # query only id 2049 is an exact positive match, outside either top-k.
    raw = [0.25, 0.25, 0, 2 / 20, 4 / 100]
    shape = [0, 0, 0, 2 / 20, 4 / 100]
    _assert_distances(result[_RAW].iloc[:96], [raw] * 96)
    _assert_distances(result[_RAW].iloc[96], [0] * 5)
    _assert_distances(result[_SHAPE], [shape] * 97)


def test_cross_fit_excludes_entire_fold_but_inference_uses_complete_reference() -> None:
    frame = _frame(12).assign(signal=10)
    train, held = next(KFold(3, shuffle=True, random_state=42).split(frame))
    frame.loc[train[:4], "signal"] = 0
    frame.loc[train[4:], "signal"] = 20
    frame.loc[train, _FIRST] = 0.0
    frame.loc[train, _LAST] = 1.0
    labels = np.ones(12, dtype=int)
    labels[train[:4]] = 0
    frame.index = 300 - 7 * frame.index
    model = DensityFeatures()
    features = model.fit_transform(frame, labels)
    assert features.index.equals(frame.index)
    # Each side has four of eight reference rows, all in the opposite end bin.
    expected = [0.25, 0.25, 0, 0.5, 0.5, 1, 1, 0, 0.5, 0.5]
    _assert_distances(features.iloc[held], [expected] * 4)
    complete = model.transform(frame.iloc[held])
    # In the full reference, fourteen bin counts now vary. Their rank gaps
    # are 1/2 and the signal gap is 1/3, giving (14/2 + 1/3) / 15 = 22/45.
    full = [0, 22 / 45, 22 / 45, 2 / 3, 2 / 3, 0, 1, 1, 2 / 3, 2 / 3]
    _assert_distances(complete, [full] * 4)
    labels[held] = 0
    peers = frame.index[held[1:]]
    frame.loc[peers, "signal"] = 500
    frame.loc[peers, _FIRST] = 0.0
    frame.loc[peers, _LAST] = 1.0
    changed = DensityFeatures().fit_transform(frame, labels)
    _assert_distances(changed.iloc[held[0]], expected)


def test_reject_invalid_reference_inputs_and_fold_configuration() -> None:
    train = _frame(3)
    labels = np.array([1, 0, 1])
    for invalid in (
        train.rename(index={1: 0}),
        train.rename(index={1: -1}),
        train.rename(index={1: "1"}),
        train.drop(columns="ee_009"),
        train.assign(**{"class": labels}),
        train.assign(signal="0"),
        train.assign(signal=np.inf),
    ):
        with pytest.raises(ValueError):
            DensityFeatures().fit(invalid, labels)
    for bad_labels in (
        pd.Series(labels, index=[2, 1, 0]),
        np.ma.array(labels, mask=[True, False, False]),
        np.array([1, np.nan, 0]),
        np.ones(3),
        labels[:, None],
        labels[:2],
    ):
        with pytest.raises(ValueError):
            DensityFeatures().fit(train, bad_labels)
    for model in (
        DensityFeatures(n_splits=1),
        DensityFeatures(n_splits=4),
        DensityFeatures(random_state=2**32),
    ):
        with pytest.raises(ValueError):
            model.fit(train, labels)
