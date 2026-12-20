from pathlib import Path

from alpha_engine.analytics.metrics import summarize_backtest_results
from alpha_engine.config import (
    DataConfig,
    ExperimentConfig,
    FactorsConfig,
    ModelsConfig,
    OutputsConfig,
    PortfolioConfig,
    ProjectConfig,
    ValidationConfig,
)
from alpha_engine.factors.library import compute_raw_factors
from alpha_engine.factors.preprocess import preprocess_factor_panel
from alpha_engine.models.alpha_models import run_walk_forward_models
from alpha_engine.portfolio.backtester import (
    run_portfolio_backtest,
    run_tc_sensitivity_sweep,
)
from tests.test_no_lookahead import _build_synthetic_market


def test_end_to_end_walk_forward_and_all_optimizers(tmp_path: Path) -> None:
    ds = _build_synthetic_market(seed=2025, n_days=720, n_assets=24)
    cfg = ExperimentConfig(
        project=ProjectConfig(name="e2e-test", seed=42),
        data=DataConfig(
            start_date="2020-01-01",
            end_date="2022-01-01",
            min_history_days=100,
            max_missing_ratio=0.1,
            cache_dir=tmp_path,
        ),
        factors=FactorsConfig(
            forward_horizon_days=5,
            decay_horizons=[1, 5],
            winsor_mad_multiplier=5.0,
            neutralize_sector=True,
            newey_west_lags=3,
        ),
        validation=ValidationConfig(
            n_splits=3,
            n_test_groups=1,
            embargo_pct=0.02,
            purge_horizon_days=5,
        ),
        models=ModelsConfig(
            initial_train_years=1,
            retrain_frequency_days=42,
            validation_window_days=63,
            rebalance_frequency_days=10,
            huber_epsilon=1.35,
            ridge_alphas=[10.0, 100.0],
            elasticnet_alphas=[0.005],
            elasticnet_l1_ratios=[0.5],
            lgbm_params={
                "n_estimators": 20,
                "learning_rate": 0.05,
                "num_leaves": 7,
                "max_depth": 3,
                "min_child_samples": 15,
                "random_state": 42,
                "n_jobs": 1,
                "verbose": -1,
            },
            mlp_params={
                "hidden_layer_sizes": [16],
                "alpha": 0.1,
                "max_iter": 200,
                "early_stopping": False,
                "random_state": 42,
            },
        ),
        portfolio=PortfolioConfig(
            cov_window_days=90,
            beta_window_days=90,
            target_gross_leverage=2.0,
            max_single_weight=0.12,
            max_sector_net_exposure=0.04,
            max_beta_exposure=0.08,
            risk_aversion=6.0,
            turnover_penalty_bps=10.0,
            impact_penalty_coeff=0.05,
            default_tc_bps=5.0,
            default_impact_coeff=0.05,
            tc_sensitivity_bps=[0.0, 5.0],
        ),
        outputs=OutputsConfig(
            results_dir=tmp_path,
            tables_dir=tmp_path,
            figures_dir=tmp_path,
            docs_dir=tmp_path,
        ),
    )

    raw_factors = compute_raw_factors(ds)
    proc_factors = preprocess_factor_panel(raw_factors, sectors=ds.sectors)
    wf = run_walk_forward_models(proc_factors, ds, cfg)

    assert set(wf.predictions.keys()) == {
        "EqualWeight",
        "Ridge",
        "ElasticNet",
        "Huber",
        "LightGBM",
        "MLP_NN",
        "Ensemble",
    }

    ens = wf.predictions["Ensemble"]
    bt_map = {
        method: run_portfolio_backtest(ens, ds, cfg, method=method, strategy_name=method)
        for method in ("decile_ls", "vol_scaled_ls", "hrp_ls", "convex_qp")
    }
    summary = summarize_backtest_results(bt_map)
    assert len(summary) == 4
    assert summary["net_sharpe"].notna().all()
    qp_bt = bt_map["convex_qp"]
    rebal_days = qp_bt.turnover_one_way > 0.0
    assert float(qp_bt.net_exposure.loc[rebal_days].abs().max()) < 1e-4
    assert abs(float(qp_bt.net_exposure.mean())) < 0.03

    # 校验交易成本敏感性扫描在默认费率处与回测主引擎逐位一致（无非调仓日漂移误计费）
    sweep = run_tc_sensitivity_sweep(
        {"convex_qp": qp_bt},
        dataset=ds,
        tc_bps_grid=[cfg.portfolio.default_tc_bps],
        impact_coeff=cfg.portfolio.default_impact_coeff,
    )
    qp_sum = summary[summary["strategy"] == "convex_qp"].iloc[0]
    assert abs(float(sweep.iloc[0]["net_cagr"]) - float(qp_sum["net_cagr"])) < 1e-12
    assert abs(float(sweep.iloc[0]["net_sharpe"]) - float(qp_sum["net_sharpe"])) < 1e-12
