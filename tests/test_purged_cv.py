import math

import numpy as np
import pandas as pd

from alpha_engine.validation.purged_cv import CombinatorialPurgedCV, PurgedKFold


def _make_panel_dates(n_days: int = 200, n_assets: int = 5, horizon: int = 5) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    calendar = pd.bdate_range("2021-01-04", periods=n_days + horizon)
    starts = np.repeat(calendar[:n_days], n_assets)
    ends = np.repeat(calendar[horizon : n_days + horizon], n_assets)
    return pd.DatetimeIndex(starts), pd.DatetimeIndex(ends)


def test_purged_kfold_zero_overlap_and_embargo() -> None:
    dates, label_ends = _make_panel_dates(n_days=180, n_assets=6, horizon=5)
    cv = PurgedKFold(n_splits=5, embargo_pct=0.05)

    unique_dates = pd.DatetimeIndex(sorted(dates.unique()))
    embargo_days = int(np.ceil(len(unique_dates) * 0.05))

    fold_count = 0
    for tr_idx, te_idx in cv.split(dates, label_ends):
        fold_count += 1
        assert np.intersect1d(tr_idx, te_idx).size == 0

        tr_starts = dates[tr_idx]
        tr_ends = label_ends[tr_idx]
        te_starts = dates[te_idx]
        te_ends = label_ends[te_idx]

        # 同一交易日所有股票不能分裂在训练集与测试集两侧
        assert set(tr_starts.unique()).isdisjoint(set(te_starts.unique()))

        # Purging 严格零重叠断言
        te_min_start = te_starts.min()
        te_max_end = te_ends.max()
        overlaps = (tr_starts <= te_max_end) & (tr_ends >= te_min_start)
        assert not np.any(overlaps), "训练集存在与测试集标签区间重叠的样本"

        # Embargo 严格禁运期断言
        te_end_pos = int(unique_dates.get_loc(te_starts.max()))
        embargo_slice = unique_dates[te_end_pos + 1 : min(len(unique_dates), te_end_pos + 1 + embargo_days)]
        assert set(tr_starts.unique()).isdisjoint(set(embargo_slice)), "训练集包含处于禁运期内的交易日"

    assert fold_count == 5


def test_combinatorial_purged_cv_counts_and_isolation() -> None:
    dates, label_ends = _make_panel_dates(n_days=180, n_assets=4, horizon=5)
    cpcv = CombinatorialPurgedCV(n_splits=6, n_test_groups=2, embargo_pct=0.03)

    assert cpcv.n_combinations == math.comb(6, 2)
    assert cpcv.n_paths == 5

    splits = list(cpcv.split(dates, label_ends))
    assert len(splits) == 15

    for tr_idx, te_idx, groups in splits:
        assert len(groups) == 2
        assert np.intersect1d(tr_idx, te_idx).size == 0
        tr_dates = set(dates[tr_idx].unique())
        te_dates = set(dates[te_idx].unique())
        assert tr_dates.isdisjoint(te_dates)
