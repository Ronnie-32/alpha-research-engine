from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_engine.data.market_data import MarketDataset


@dataclass(frozen=True)
class AShareBacktestResult:
    strategy_name: str
    gross_returns: pd.Series
    net_returns: pd.Series
    benchmark_returns: pd.Series
    excess_returns: pd.Series
    turnover_one_way: pd.Series
    weights_history: pd.DataFrame
    limit_up_blocked: int
    limit_down_blocked: int


def detect_a_share_limit_days(
    dataset: MarketDataset,
    main_board_threshold: float = 0.097,
    chinext_threshold: float = 0.195,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 识别 A 股涨停一字/封板（无法买入）与跌停封板（无法卖出），区分主板 10% 与创业板 20%
    ret = dataset.returns
    close = dataset.close
    high = dataset.high
    low = dataset.low

    thresholds = pd.Series(
        {
            t: chinext_threshold if t.startswith("300") or t.startswith("688") else main_board_threshold
            for t in close.columns
        }
    )
    is_limit_up = ret.ge(thresholds, axis=1) & ((high - close).abs() / close.clip(lower=1e-6) < 0.005)
    is_limit_down = ret.le(-thresholds, axis=1) & ((close - low).abs() / close.clip(lower=1e-6) < 0.005)
    return is_limit_up.fillna(False), is_limit_down.fillna(False)


def apply_limit_constraints(
    target_w: pd.Series,
    current_w: pd.Series,
    limit_up_row: pd.Series,
    limit_down_row: pd.Series,
    max_single_weight: float = 0.06,
) -> tuple[pd.Series, int, int]:
    # 涨停标的禁止加仓（保留原仓位），跌停标的禁止减仓（保留原仓位），剩余资金按比例分配给可交易标的
    w_exec = target_w.copy()
    want_buy = target_w > current_w + 1e-8
    want_sell = target_w < current_w - 1e-8

    blocked_up = want_buy & limit_up_row.reindex(target_w.index).fillna(False)
    blocked_down = want_sell & limit_down_row.reindex(target_w.index).fillna(False)

    w_exec.loc[blocked_up] = current_w.loc[blocked_up]
    w_exec.loc[blocked_down] = current_w.loc[blocked_down]

    frozen = blocked_up | blocked_down
    free = ~frozen
    frozen_sum = float(w_exec.loc[frozen].sum())
    free_target_sum = float(w_exec.loc[free].sum())
    remaining = max(0.0, 1.0 - frozen_sum)

    if free_target_sum > 1e-12 and remaining > 0.0:
        w_exec.loc[free] = (w_exec.loc[free] / free_target_sum) * remaining
        w_exec.loc[free] = w_exec.loc[free].clip(upper=max_single_weight)
        # 二次归一化保持满仓约束
        new_free_sum = float(w_exec.loc[free].sum())
        if new_free_sum > 1e-12:
            w_exec.loc[free] = (w_exec.loc[free] / new_free_sum) * remaining

    return w_exec, int(blocked_up.sum()), int(blocked_down.sum())


def compute_a_share_tc(
    delta_w: pd.Series,
    buy_fee_bps: float = 5.0,
    sell_fee_bps: float = 5.0,
    stamp_duty_bps: float = 5.0,
) -> float:
    # A 股真实非对称税费：买入端佣金滑点，卖出端佣金滑点叠加单边印花税（5 bps）
    buys = float(delta_w.clip(lower=0.0).sum())
    sells = float((-delta_w).clip(lower=0.0).sum())
    return (buy_fee_bps / 1e4) * buys + ((sell_fee_bps + stamp_duty_bps) / 1e4) * sells


def sector_neutral_long_only_weights(
    signal: pd.Series,
    sectors: pd.Series,
    tilt_strength: float = 0.65,
    max_single_weight: float = 0.06,
) -> pd.Series:
    # 行业中性纯多头指数增强：各行业权重等于基准等权比例，行业内部按信号秩超配强股、低配弱股
    valid = signal.dropna()
    weights = pd.Series(0.0, index=signal.index)
    if len(valid) < 16:
        return weights

    sec_aligned = sectors.reindex(valid.index)
    sec_counts = sec_aligned.value_counts()
    total_valid = float(len(valid))

    for sec_name, cnt in sec_counts.items():
        members = sec_aligned[sec_aligned == sec_name].index
        sec_budget = float(cnt) / total_valid
        sub_sig = valid.loc[members]
        # 行业内映射到 [-1, 1] 后构造非负倾斜权重
        ranks = sub_sig.rank(method="average", pct=True)
        centered = 2.0 * ranks - 1.0
        raw_tilt = (1.0 + tilt_strength * centered).clip(lower=0.0)
        if float(raw_tilt.sum()) <= 1e-12:
            sec_w = pd.Series(sec_budget / len(members), index=members)
        else:
            sec_w = (raw_tilt / float(raw_tilt.sum())) * sec_budget
        weights.loc[members] = sec_w

    weights = weights.clip(lower=0.0, upper=max_single_weight)
    total_w = float(weights.sum())
    if total_w > 1e-12:
        weights /= total_w
    return weights


def run_a_share_enhanced_backtest(
    signal_panel: pd.DataFrame,
    dataset: MarketDataset,
    strategy_name: str,
    rebalance_freq: int = 10,
    buy_fee_bps: float = 5.0,
    sell_fee_bps: float = 5.0,
    stamp_duty_bps: float = 5.0,
    tilt_strength: float = 0.75,
    max_single_weight: float = 0.06,
) -> AShareBacktestResult:
    returns = dataset.returns
    bench_ret = dataset.macro["spy_ret"].reindex(returns.index).fillna(0.0)
    sectors = dataset.sectors
    limit_up, limit_down = detect_a_share_limit_days(dataset)

    signal_dates = signal_panel.index.intersection(returns.index).sort_values()
    all_dates = returns.index
    tickers = list(returns.columns)
    rebal_set = set(signal_dates[::rebalance_freq])

    current_w = pd.Series(0.0, index=tickers)
    gross_list: list[tuple[pd.Timestamp, float]] = []
    net_list: list[tuple[pd.Timestamp, float]] = []
    bench_list: list[tuple[pd.Timestamp, float]] = []
    to_list: list[tuple[pd.Timestamp, float]] = []
    w_rows: list[tuple[pd.Timestamp, pd.Series]] = []

    total_up_blocked = 0
    total_down_blocked = 0

    for idx_pos, decision_dt in enumerate(signal_dates[:-1]):
        next_pos = int(all_dates.get_loc(decision_dt)) + 1
        if next_pos >= len(all_dates):
            break
        exec_dt = all_dates[next_pos]

        if decision_dt in rebal_set or idx_pos == 0:
            sig_t = signal_panel.loc[decision_dt].reindex(tickers)
            raw_target = sector_neutral_long_only_weights(
                sig_t,
                sectors=sectors,
                tilt_strength=tilt_strength,
                max_single_weight=max_single_weight,
            )
            exec_w, n_up, n_down = apply_limit_constraints(
                target_w=raw_target,
                current_w=current_w,
                limit_up_row=limit_up.loc[exec_dt],
                limit_down_row=limit_down.loc[exec_dt],
                max_single_weight=max_single_weight,
            )
            total_up_blocked += n_up
            total_down_blocked += n_down
            delta_w = exec_w - current_w
            one_way_to = 0.5 * float(delta_w.abs().sum())
            tc_cost = compute_a_share_tc(
                delta_w,
                buy_fee_bps=buy_fee_bps,
                sell_fee_bps=sell_fee_bps,
                stamp_duty_bps=stamp_duty_bps,
            )
            active_w = exec_w
        else:
            one_way_to = 0.0
            tc_cost = 0.0
            active_w = current_w

        r_next = returns.loc[exec_dt].reindex(tickers).fillna(0.0)
        port_gross = float(np.dot(active_w.to_numpy(dtype=float), r_next.to_numpy(dtype=float)))
        port_net = port_gross - tc_cost

        gross_list.append((exec_dt, port_gross))
        net_list.append((exec_dt, port_net))
        bench_list.append((exec_dt, float(bench_ret.loc[exec_dt])))
        to_list.append((exec_dt, one_way_to))
        w_rows.append((exec_dt, active_w.copy()))

        denom = max(1.0 + port_gross, 0.1)
        current_w = active_w * (1.0 + r_next) / denom

    gross_s = pd.Series(dict(gross_list), name=f"{strategy_name}_gross")
    net_s = pd.Series(dict(net_list), name=f"{strategy_name}_net")
    bench_s = pd.Series(dict(bench_list), name="CSI300_ETF")
    excess_s = (net_s - bench_s).rename(f"{strategy_name}_excess")
    to_s = pd.Series(dict(to_list), name=f"{strategy_name}_turnover")
    w_df = pd.DataFrame({dt: s for dt, s in w_rows}).T
    w_df.index.name = "date"

    return AShareBacktestResult(
        strategy_name=strategy_name,
        gross_returns=gross_s,
        net_returns=net_s,
        benchmark_returns=bench_s,
        excess_returns=excess_s,
        turnover_one_way=to_s,
        weights_history=w_df,
        limit_up_blocked=total_up_blocked,
        limit_down_blocked=total_down_blocked,
    )
