from pathlib import Path

from alpha_engine.config import load_config


def test_default_experiment_config_loads_and_validates() -> None:
    cfg = load_config(Path("configs/experiment_config.yaml"))
    assert cfg.project.seed == 42
    assert cfg.factors.forward_horizon_days >= 1
    assert 0.0 <= cfg.validation.embargo_pct < 0.5
    assert cfg.portfolio.target_gross_leverage > 0.0
    assert 0.0 < cfg.portfolio.max_single_weight <= 0.2
    assert cfg.portfolio.max_sector_net_exposure <= 0.05
    assert cfg.portfolio.max_beta_exposure <= 0.1
