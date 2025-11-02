"""
Configuration module for loading and validating YAML configuration.

Provides dataclasses for structured access to configuration parameters.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class PathsConfig:
    """Configuration for file paths."""

    raw_dir: str
    processed_dir: str
    models_dir: str
    interactions_raw: str
    items_raw: str
    interactions_train: str
    interactions_val: str
    interactions_test: str
    items_processed: str
    user2idx: str
    item2idx: str
    als_model: str
    item_embeddings: str
    user_embeddings: str
    hybrid_recs: str
    metrics_report: str


@dataclass
class SparkConfig:
    """Configuration for Spark."""

    master: str
    driver_memory: str
    executor_memory: str
    app_name: str
    log_level: str = "WARN"


@dataclass
class SyntheticConfig:
    """Configuration for synthetic data generation."""

    n_users: int
    n_items: int
    n_interactions: int
    categories: List[str]


@dataclass
class DataConfig:
    """Configuration for data processing."""

    min_user_interactions: int
    min_item_interactions: int
    test_holdout_per_user: int
    val_holdout_per_user: int
    synthetic: SyntheticConfig


@dataclass
class ALSConfig:
    """Configuration for ALS model."""

    implicit: bool
    rank: int
    reg_param: float
    alpha_implicit: float
    max_iter: int
    nonnegative: bool
    cold_start_strategy: str = "drop"


@dataclass
class UserProfileConfig:
    """Configuration for user profile generation."""

    use_recency_decay: bool
    recency_lambda: float


@dataclass
class BERTConfig:
    """Configuration for BERT embeddings."""

    model_name: str
    max_length: int
    batch_size: int
    pooling: str
    user_profile: UserProfileConfig


@dataclass
class HybridConfig:
    """Configuration for hybrid ranking."""

    alpha: float
    candidate_top_m: int
    top_k: int
    normalization: str
    exclude_seen: bool


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""

    ks: List[int]


@dataclass
class APIConfig:
    """Configuration for API server."""

    host: str
    port: int
    reload: bool
    cache_size: int


@dataclass
class DemoConfig:
    """Configuration for Streamlit demo."""

    default_user: str
    default_k: int
    default_strategy: str


@dataclass
class Config:
    """Main configuration dataclass."""

    seed: int
    paths: PathsConfig
    spark: SparkConfig
    data: DataConfig
    als: ALSConfig
    bert: BERTConfig
    hybrid: HybridConfig
    evaluation: EvaluationConfig
    api: APIConfig
    demo: DemoConfig


def load_config(config_path: str = "conf/config.yaml") -> Config:
    """
    Load configuration from YAML file.

    Parameters
    ----------
    config_path : str
        Path to YAML configuration file.

    Returns
    -------
    Config
        Parsed configuration object.

    Raises
    ------
    FileNotFoundError
        If config file does not exist.
    yaml.YAMLError
        If config file is malformed.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file, "r") as f:
        raw_config = yaml.safe_load(f)

    return _parse_config(raw_config)


def _parse_config(raw: Dict[str, Any]) -> Config:
    """
    Parse raw configuration dictionary into dataclass.

    Parameters
    ----------
    raw : dict
        Raw configuration dictionary from YAML.

    Returns
    -------
    Config
        Parsed configuration object.
    """
    return Config(
        seed=raw["seed"],
        paths=PathsConfig(**raw["paths"]),
        spark=SparkConfig(**raw["spark"]),
        data=DataConfig(
            min_user_interactions=raw["data"]["min_user_interactions"],
            min_item_interactions=raw["data"]["min_item_interactions"],
            test_holdout_per_user=raw["data"]["test_holdout_per_user"],
            val_holdout_per_user=raw["data"]["val_holdout_per_user"],
            synthetic=SyntheticConfig(**raw["data"]["synthetic"]),
        ),
        als=ALSConfig(**raw["als"]),
        bert=BERTConfig(
            model_name=raw["bert"]["model_name"],
            max_length=raw["bert"]["max_length"],
            batch_size=raw["bert"]["batch_size"],
            pooling=raw["bert"]["pooling"],
            user_profile=UserProfileConfig(**raw["bert"]["user_profile"]),
        ),
        hybrid=HybridConfig(**raw["hybrid"]),
        evaluation=EvaluationConfig(**raw["evaluation"]),
        api=APIConfig(**raw["api"]),
        demo=DemoConfig(**raw["demo"]),
    )


def save_config(config: Config, output_path: str) -> None:
    """
    Save configuration to YAML file.

    Parameters
    ----------
    config : Config
        Configuration object to save.
    output_path : str
        Path to output YAML file.
    """
    # Convert dataclasses to dict
    import dataclasses

    config_dict = dataclasses.asdict(config)

    with open(output_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

