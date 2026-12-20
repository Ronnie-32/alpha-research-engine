from itertools import combinations
from typing import Iterator

import numpy as np
import pandas as pd


def _validate_time_inputs(
    dates: pd.DatetimeIndex,
    label_end_dates: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    if len(dates) != len(label_end_dates):
        raise ValueError("样本日期与标签结束日期长度不一致")
    start_ns = pd.DatetimeIndex(dates).asi8
    end_ns = pd.DatetimeIndex(label_end_dates).asi8
    if np.any(end_ns < start_ns):
        raise ValueError("存在标签结束日期早于样本起始日期的非法记录")
    return start_ns, end_ns


class PurgedKFold:
    # 基于 Marcos López de Prado (2018) 第 7 章的带清理与禁运期时间序列交叉验证
    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01) -> None:
        if n_splits < 2:
            raise ValueError("n_splits 必须大于等于 2")
        if not (0.0 <= embargo_pct < 0.5):
            raise ValueError("embargo_pct 必须在 [0.0, 0.5) 范围内")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        dates: pd.DatetimeIndex,
        label_end_dates: pd.DatetimeIndex,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        start_ns, end_ns = _validate_time_inputs(dates, label_end_dates)
        unique_dates = np.unique(start_ns)
        n_unique = unique_dates.size
        if n_unique < self.n_splits:
            raise ValueError(f"唯一交易日数量 ({n_unique}) 小于折数 ({self.n_splits})")

        embargo_days = int(np.ceil(n_unique * self.embargo_pct))
        fold_blocks = np.array_split(unique_dates, self.n_splits)

        for test_dates in fold_blocks:
            test_start = test_dates[0]
            test_end = test_dates[-1]

            test_mask = (start_ns >= test_start) & (start_ns <= test_end)
            test_max_label_end = int(np.max(end_ns[test_mask]))

            # Embargo 边界：紧接测试集最后一个交易日之后的 embargo_days 个交易日
            test_end_pos = int(np.searchsorted(unique_dates, test_end, side="right")) - 1
            embargo_pos = min(n_unique - 1, test_end_pos + embargo_days)
            embargo_end = unique_dates[embargo_pos]

            # Purging 条件：任何训练样本标签区间 [start, end] 与测试区间 [test_start, test_max_label_end] 重叠即剔除
            overlaps_test = (start_ns <= test_max_label_end) & (end_ns >= test_start)
            in_embargo = (start_ns > test_end) & (start_ns <= embargo_end)

            train_mask = (~test_mask) & (~overlaps_test) & (~in_embargo)
            train_idx = np.flatnonzero(train_mask)
            test_idx = np.flatnonzero(test_mask)

            if train_idx.size == 0 or test_idx.size == 0:
                raise RuntimeError("PurgedKFold 产生空的训练集或测试集，请调小 embargo_pct 或 n_splits")

            yield train_idx, test_idx


class CombinatorialPurgedCV:
    # 基于 Marcos López de Prado (2018) 第 12 章的组合清理交叉验证 (CPCV)
    def __init__(
        self,
        n_splits: int = 6,
        n_test_groups: int = 2,
        embargo_pct: float = 0.02,
    ) -> None:
        if n_splits < 3:
            raise ValueError("n_splits 必须大于等于 3")
        if not (1 <= n_test_groups < n_splits):
            raise ValueError("n_test_groups 必须满足 1 <= n_test_groups < n_splits")
        if not (0.0 <= embargo_pct < 0.5):
            raise ValueError("embargo_pct 必须在 [0.0, 0.5) 范围内")
        self.n_splits = n_splits
        self.n_test_groups = n_test_groups
        self.embargo_pct = embargo_pct

    @property
    def n_combinations(self) -> int:
        return len(list(combinations(range(self.n_splits), self.n_test_groups)))

    @property
    def n_paths(self) -> int:
        # 每条完整样本外路径覆盖全部 n_splits 个时间块
        return (self.n_combinations * self.n_test_groups) // self.n_splits

    def split(
        self,
        dates: pd.DatetimeIndex,
        label_end_dates: pd.DatetimeIndex,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, tuple[int, ...]]]:
        start_ns, end_ns = _validate_time_inputs(dates, label_end_dates)
        unique_dates = np.unique(start_ns)
        n_unique = unique_dates.size
        if n_unique < self.n_splits:
            raise ValueError(f"唯一交易日数量 ({n_unique}) 小于分组数 ({self.n_splits})")

        embargo_days = int(np.ceil(n_unique * self.embargo_pct))
        group_blocks = np.array_split(unique_dates, self.n_splits)

        for test_groups in combinations(range(self.n_splits), self.n_test_groups):
            test_mask = np.zeros(start_ns.size, dtype=bool)
            excluded_mask = np.zeros(start_ns.size, dtype=bool)

            for grp_id in test_groups:
                grp_dates = group_blocks[grp_id]
                grp_start = grp_dates[0]
                grp_end = grp_dates[-1]
                grp_mask = (start_ns >= grp_start) & (start_ns <= grp_end)
                test_mask |= grp_mask

                grp_max_label_end = int(np.max(end_ns[grp_mask]))
                overlaps = (start_ns <= grp_max_label_end) & (end_ns >= grp_start)

                grp_end_pos = int(np.searchsorted(unique_dates, grp_end, side="right")) - 1
                embargo_pos = min(n_unique - 1, grp_end_pos + embargo_days)
                embargo_end = unique_dates[embargo_pos]
                in_embargo = (start_ns > grp_end) & (start_ns <= embargo_end)

                excluded_mask |= grp_mask | overlaps | in_embargo

            train_idx = np.flatnonzero(~excluded_mask)
            test_idx = np.flatnonzero(test_mask)
            if train_idx.size == 0 or test_idx.size == 0:
                raise RuntimeError("CPCV 产生空的训练集或测试集")

            yield train_idx, test_idx, test_groups
