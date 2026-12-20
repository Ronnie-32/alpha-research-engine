from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    seed: int


@dataclass(frozen=True)
class DataConfig:
    start_date: str
    end_date: str
    min_history_days: int
    max_missing_ratio: float
    cache_dir: Path


@dataclass(frozen=True)
class FactorsConfig:
    forward_horizon_days: int
    decay_horizons: list[int]
    winsor_mad_multiplier: float
    neutralize_sector: bool
    newey_west_lags: int


@dataclass(frozen=True)
class ValidationConfig:
    n_splits: int
    n_test_groups: int
    embargo_pct: float
    purge_horizon_days: int


@dataclass(frozen=True)
class ModelsConfig:
    initial_train_years: int
    retrain_frequency_days: int
    validation_window_days: int
    rebalance_frequency_days: int
    huber_epsilon: float
    ridge_alphas: list[float]
    elasticnet_alphas: list[float]
    elasticnet_l1_ratios: list[float]
    lgbm_params: dict[str, Any]
    mlp_params: dict[str, Any]


@dataclass(frozen=True)
class PortfolioConfig:
    cov_window_days: int
    beta_window_days: int
    target_gross_leverage: float
    max_single_weight: float
    max_sector_net_exposure: float
    max_beta_exposure: float
    risk_aversion: float
    turnover_penalty_bps: float
    impact_penalty_coeff: float
    default_tc_bps: float
    default_impact_coeff: float
    tc_sensitivity_bps: list[float]


@dataclass(frozen=True)
class OutputsConfig:
    results_dir: Path
    tables_dir: Path
    figures_dir: Path
    docs_dir: Path


@dataclass(frozen=True)
class ExperimentConfig:
    project: ProjectConfig
    data: DataConfig
    factors: FactorsConfig
    validation: ValidationConfig
    models: ModelsConfig
    portfolio: PortfolioConfig
    outputs: OutputsConfig


def load_config(config_path: str | Path) -> ExperimentConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    root = path.parent.parent if path.parent.name == "configs" else Path.cwd()

    return ExperimentConfig(
        project=ProjectConfig(**raw["project"]),
        data=DataConfig(
            start_date=raw["data"]["start_date"],
            end_date=raw["data"]["end_date"],
            min_history_days=int(raw["data"]["min_history_days"]),
            max_missing_ratio=float(raw["data"]["max_missing_ratio"]),
            cache_dir=(root / raw["data"]["cache_dir"]).resolve(),
        ),
        factors=FactorsConfig(**raw["factors"]),
        validation=ValidationConfig(**raw["validation"]),
        models=ModelsConfig(**raw["models"]),
        portfolio=PortfolioConfig(**raw["portfolio"]),
        outputs=OutputsConfig(
            results_dir=(root / raw["outputs"]["results_dir"]).resolve(),
            tables_dir=(root / raw["outputs"]["tables_dir"]).resolve(),
            figures_dir=(root / raw["outputs"]["figures_dir"]).resolve(),
            docs_dir=(root / raw["outputs"]["docs_dir"]).resolve(),
        ),
    )
