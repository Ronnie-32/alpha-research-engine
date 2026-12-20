import pandas as pd

from alpha_engine.portfolio.a_share_rules import (
    apply_limit_constraints,
    compute_a_share_tc,
    sector_neutral_long_only_weights,
)


def test_a_share_limit_up_down_blocks_trades() -> None:
    current_w = pd.Series({"A": 0.20, "B": 0.30, "C": 0.25, "D": 0.25})
    target_w = pd.Series({"A": 0.35, "B": 0.10, "C": 0.30, "D": 0.25})
    limit_up = pd.Series({"A": True, "B": False, "C": False, "D": False})
    limit_down = pd.Series({"A": False, "B": True, "C": False, "D": False})

    exec_w, n_up, n_down = apply_limit_constraints(
        target_w=target_w,
        current_w=current_w,
        limit_up_row=limit_up,
        limit_down_row=limit_down,
        max_single_weight=0.40,
    )
    assert n_up == 1
    assert n_down == 1
    assert abs(float(exec_w["A"]) - 0.20) < 1e-12
    assert abs(float(exec_w["B"]) - 0.30) < 1e-12
    assert abs(float(exec_w.sum()) - 1.0) < 1e-10


def test_a_share_asymmetric_stamp_duty_and_long_only_weights() -> None:
    dw = pd.Series({"A": 0.20, "B": -0.20})
    tc = compute_a_share_tc(dw, buy_fee_bps=5.0, sell_fee_bps=5.0, stamp_duty_bps=5.0)
    expected = 0.0005 * 0.20 + 0.0010 * 0.20
    assert abs(tc - expected) < 1e-12

    tickers = [f"S{i}" for i in range(16)]
    sectors = pd.Series({t: f"Sec_{i % 4}" for i, t in enumerate(tickers)})
    sig = pd.Series({t: float(i) for i, t in enumerate(tickers)})
    w = sector_neutral_long_only_weights(sig, sectors, tilt_strength=0.6, max_single_weight=0.15)
    assert abs(float(w.sum()) - 1.0) < 1e-10
    assert float(w.min()) >= 0.0
    assert float(w.max()) <= 0.15 + 1e-10
