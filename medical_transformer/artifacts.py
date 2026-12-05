from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import optuna
import pandas as pd
import torch

from dataset.generator_protocol import TrajectoryGenerator
from dataset.greedy_trajectory_generator import GreedyTrajectoryGenerator
from dataset.interaction_generator import InteractionGenerator
from dataset.latent_state_generator import LatentStateGenerator
from dataset.markov_trajectory_generator import MarkovTrajectoryGenerator
from dataset.medical_sequence_dataset import MedicalSequenceDataset
from dataset.sequence_generator import SequenceGenerator
from medical_transformer.hyperopt import (
    ArchitectureName,
    ObjectiveMetric,
    run_hyperparameter_search,
    train_config_from_params,
    train_config_from_study,
)
from medical_transformer.train import (
    DataBundle,
    DataSplit,
    TrainConfig,
    build_model,
    train_model,
)
from medical_transformer.run_log import logged_operation, logger, record_event

DEFAULT_CACHE_DIR = Path("artifacts")
CACHE_DIR = DEFAULT_CACHE_DIR

GeneratorKind = Literal["markov", "interaction", "latent", "greedy"]


@dataclass
class DatasetGenerationConfig:
    rng_seed: int = 0
    n_sequences: int = 10000
    max_steps: int = 50
    n_cabinets: int = 6
    condition_specs: list[int] = field(default_factory=lambda: [3, 2, 4])
    transition_bias: float = 5.0
    self_loop_bias: float = 0.4
    cabinet_bias_strength: float = 8.0
    cabinet_floor: float = 0.15
    condition_floor: float = 0.10
    pad_cabinet_token_id: int = 0
    pad_to_max_length: bool = True
    encode_condition_pad_for_model: bool = True
    generator_kind: GeneratorKind = "markov"
    generator_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.generator_kind == "markov" and not self.generator_params:
            # Keep cache keys and fingerprints of existing Markov runs unchanged.
            del data["generator_kind"]
            del data["generator_params"]
        return data


@dataclass
class DataSplitConfig:
    val_ratio: float = 0.2
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OptunaRunConfig:
    n_trials: int = 20
    num_epochs: int = 5
    objective_metric: ObjectiveMetric = "val_loss"
    track_rollout: bool = False
    study_name: str = "medical_transformer"
    seed: int = 0
    architecture: ArchitectureName = "interleaved"
    phase_a_epochs: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _config_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / name / "config.json"


def _configs_match(current: dict[str, Any], cache_dir: Path, name: str) -> bool:
    path = _config_path(cache_dir, name)
    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    return saved == current


def _save_config(cache_dir: Path, name: str, config: dict[str, Any]) -> None:
    target = _config_path(cache_dir, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config, indent=2, sort_keys=True))


def make_generator(config: DatasetGenerationConfig) -> SequenceGenerator:
    return SequenceGenerator(
        rng_seed=config.rng_seed,
        n_cabinets=config.n_cabinets,
        condition_specs=config.condition_specs,
        transition_bias=config.transition_bias,
        self_loop_bias=config.self_loop_bias,
        cabinet_bias_strength=config.cabinet_bias_strength,
        cabinet_floor=config.cabinet_floor,
        condition_floor=config.condition_floor,
    )


def make_trajectory_generator(config: DatasetGenerationConfig) -> TrajectoryGenerator:
    """Generator selected by ``config.generator_kind``.

    ``markov`` wraps ``make_generator(config)``. ``interaction`` shares
    ``transition_bias`` and the cabinet and floor settings, but keeps its own
    ``self_loop_bias`` (the Markov 0.4 would remove the persistence effect).
    ``latent`` shares the cabinet settings. ``generator_params`` adds
    kind-specific keyword arguments.
    """
    params = dict(config.generator_params)
    if config.generator_kind == "markov":
        if params:
            raise ValueError("markov generator takes no generator_params")
        return MarkovTrajectoryGenerator(make_generator(config))
    if config.generator_kind == "interaction":
        return InteractionGenerator(
            rng_seed=config.rng_seed,
            n_cabinets=config.n_cabinets,
            condition_specs=config.condition_specs,
            transition_bias=config.transition_bias,
            cabinet_bias_strength=config.cabinet_bias_strength,
            cabinet_floor=config.cabinet_floor,
            condition_floor=config.condition_floor,
            **params,
        )
    if config.generator_kind == "latent":
        return LatentStateGenerator(
            rng_seed=config.rng_seed,
            n_cabinets=config.n_cabinets,
            condition_specs=config.condition_specs,
            cabinet_bias_strength=config.cabinet_bias_strength,
            cabinet_floor=config.cabinet_floor,
            **params,
        )
    if config.generator_kind == "greedy":
        base = params.pop("base_kind", "markov")
        if params:
            raise ValueError(
                "greedy generator_params only accepts base_kind, "
                f"got {sorted(params)}"
            )
        if base not in ("markov", "interaction", "latent"):
            raise ValueError(
                f"greedy base_kind must be a stochastic kind, got {base!r}"
            )
        inner = make_trajectory_generator(
            replace(config, generator_kind=base, generator_params={})
        )
        return GreedyTrajectoryGenerator(inner)
    raise ValueError(f"unknown generator_kind {config.generator_kind!r}")


@logged_operation("dataset")
def load_or_generate_dataset(
    config: DatasetGenerationConfig,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_regenerate: bool = False,
) -> MedicalSequenceDataset:
    cache_dir = Path(cache_dir)
    config_dict = config.to_dict()
    dataset_path = cache_dir / "dataset" / "dataset.pkl"

    if (
        not force_regenerate
        and _configs_match(config_dict, cache_dir, "dataset")
        and dataset_path.exists()
    ):
        with dataset_path.open("rb") as handle:
            logger.info("Loaded cached dataset from %s", dataset_path)
            record_event(
                status="cached",
                message="loaded cached dataset",
                paths={"dataset": str(dataset_path)},
            )
            return pickle.load(handle)

    generator = make_trajectory_generator(config)
    dataset = MedicalSequenceDataset.from_generator(
        generator=generator,
        n_sequences=config.n_sequences,
        max_steps=config.max_steps,
        pad_cabinet_token_id=config.pad_cabinet_token_id,
        pad_to_max_length=config.pad_to_max_length,
        encode_condition_pad_for_model=config.encode_condition_pad_for_model,
    )

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("wb") as handle:
        pickle.dump(dataset, handle)
    _save_config(cache_dir, "dataset", config_dict)
    logger.info("Generated and cached dataset at %s", dataset_path)
    return dataset


def _subset_index_fingerprint(subset: Any) -> dict[str, Any] | None:
    raw = getattr(subset, "indices", None)
    if raw is None:
        return None
    indices = [int(i) for i in list(raw)]
    return {
        "size": len(indices),
        "sha256": hashlib.sha256(
            json.dumps(indices, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def data_context_fingerprint(
    dataset_config: DatasetGenerationConfig,
    split_config: DataSplitConfig,
    data_split: DataSplit,
) -> dict[str, Any]:
    return {
        "dataset": dataset_config.to_dict(),
        "split": split_config.to_dict(),
        "hpo_train": _subset_index_fingerprint(data_split.train_dataset),
        "hpo_val": _subset_index_fingerprint(data_split.val_dataset),
        "feature_cardinalities": data_split.feature_cardinalities,
        "num_cabinets": data_split.num_cabinets,
        "max_seq_len": data_split.max_seq_len,
        "max_conditions_len": data_split.max_conditions_len,
        "max_cabinets_len": data_split.max_cabinets_len,
    }


# Back-compat alias for older call sites.
_data_context_fingerprint = data_context_fingerprint


def _save_experiment_record(
    cache_dir: Path,
    experiment_label: str,
    *,
    training_config: dict[str, Any],
    epoch_records: list[dict[str, Any]],
    optuna_params: dict[str, Any] | None,
) -> Path:
    experiment_dir = cache_dir / "experiments" / experiment_label
    experiment_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = experiment_dir / "manifest.json"
    manifest = {
        "label": experiment_label,
        "training_config": training_config,
        "optuna_params": optuna_params,
        "final_epoch": epoch_records[-1] if epoch_records else None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest_path


def _load_cached_optuna_params(
    cache_dir: Path,
    search_config: dict[str, Any],
    *,
    force_rerun: bool,
    best_params_path: Path,
    final_epochs: int,
    architecture: str = "interleaved",
) -> TrainConfig | None:
    if force_rerun or not _configs_match(search_config, cache_dir, "optuna"):
        return None
    if not best_params_path.exists():
        return None

    params = json.loads(best_params_path.read_text())
    logger.info("Loaded cached Optuna best params from %s", best_params_path)
    record_event(
        status="cached",
        message="loaded cached Optuna parameters",
        paths={"best_params": str(best_params_path)},
    )
    return train_config_from_params(
        params,
        num_epochs=final_epochs,
        architecture=architecture,  # type: ignore[arg-type]
    )


@logged_operation("optuna")
def load_or_run_optuna(
    data_split: DataSplit,
    device: torch.device,
    *,
    dataset_config: DatasetGenerationConfig,
    split_config: DataSplitConfig,
    optuna_config: OptunaRunConfig,
    final_epochs: int,
    run_search: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_rerun: bool = False,
) -> tuple[TrainConfig, optuna.Study | None]:
    cache_dir = Path(cache_dir)
    context = _data_context_fingerprint(dataset_config, split_config, data_split)
    search_config = {
        "context": context,
        "optuna": optuna_config.to_dict(),
    }
    best_params_path = cache_dir / "optuna" / "best_params.json"

    cached_config = _load_cached_optuna_params(
        cache_dir,
        search_config,
        force_rerun=force_rerun,
        best_params_path=best_params_path,
        final_epochs=final_epochs,
        architecture=optuna_config.architecture,
    )
    if cached_config is not None:
        return cached_config, None

    if not run_search:
        config = TrainConfig(
            num_epochs=final_epochs, architecture=optuna_config.architecture
        )
        logger.info("Optuna search skipped; using default TrainConfig")
        return config, None

    study = run_hyperparameter_search(
        data_split,
        device,
        n_trials=optuna_config.n_trials,
        num_epochs=optuna_config.num_epochs,
        objective_metric=optuna_config.objective_metric,
        track_rollout=optuna_config.track_rollout,
        study_name=optuna_config.study_name,
        seed=optuna_config.seed,
        architecture=optuna_config.architecture,
        phase_a_epochs=optuna_config.phase_a_epochs,
    )

    best_params_path.parent.mkdir(parents=True, exist_ok=True)
    best_params_path.write_text(json.dumps(study.best_trial.params, indent=2))
    _save_config(cache_dir, "optuna", search_config)
    logger.info(
        "Cached Optuna best trial #%s (value=%.4f)",
        study.best_trial.number,
        study.best_trial.value,
    )
    return (
        train_config_from_study(
            study, num_epochs=final_epochs, architecture=optuna_config.architecture
        ),
        study,
    )


def _maybe_save_experiment(
    *,
    save_experiment: bool,
    experiment_label: str | None,
    cache_dir: Path,
    training_config: dict[str, Any],
    epoch_records: list[dict[str, Any]],
    optuna_params: dict[str, Any] | None,
) -> None:
    if not save_experiment:
        return
    if experiment_label is None:
        raise ValueError("experiment_label is required when save_experiment=True")
    manifest_path = _save_experiment_record(
        cache_dir,
        experiment_label,
        training_config=training_config,
        epoch_records=epoch_records,
        optuna_params=optuna_params,
    )
    logger.info("Saved experiment manifest to %s", manifest_path)


@logged_operation("training")
def load_or_train_model(
    data: DataBundle,
    config: TrainConfig,
    device: torch.device,
    *,
    dataset_config: DatasetGenerationConfig,
    split_config: DataSplitConfig,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_retrain: bool = False,
    track_rollout: bool = True,
    save_experiment: bool = False,
    experiment_label: str | None = None,
    optuna_params: dict[str, Any] | None = None,
) -> tuple[torch.nn.Module, list[dict[str, Any]]]:
    cache_dir = Path(cache_dir)
    context = _data_context_fingerprint(dataset_config, split_config, data)
    training_config = {
        "context": context,
        "train": config.to_dict(),
    }
    model_path = cache_dir / "training" / "model.pt"
    records_path = cache_dir / "training" / "epoch_records.csv"

    model = build_model(config, data, device)

    if (
        not force_retrain
        and _configs_match(training_config, cache_dir, "training")
        and model_path.exists()
        and records_path.exists()
    ):
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        try:
            model.load_state_dict(checkpoint)
        except RuntimeError as exc:
            logger.warning(
                "Cached model checkpoint is incompatible with the current model "
                "(%s); retraining.",
                exc,
            )
        else:
            epoch_records = pd.read_csv(records_path).to_dict(orient="records")
            logger.info("Loaded cached model from %s", model_path)
            logger.info("Loaded cached metrics from %s", records_path)
            record_event(
                status="cached",
                message="loaded cached model and metrics",
                paths={"model": str(model_path), "metrics": str(records_path)},
            )
            _maybe_save_experiment(
                save_experiment=save_experiment,
                experiment_label=experiment_label,
                cache_dir=cache_dir,
                training_config=training_config,
                epoch_records=epoch_records,
                optuna_params=optuna_params,
            )
            return model, epoch_records

    epoch_records = train_model(
        model,
        data,
        config,
        device,
        track_rollout=track_rollout,
        rng_seed=split_config.seed,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    pd.DataFrame(epoch_records).to_csv(records_path, index=False)
    _save_config(cache_dir, "training", training_config)
    logger.info("Trained and cached model at %s", model_path)

    _maybe_save_experiment(
        save_experiment=save_experiment,
        experiment_label=experiment_label,
        cache_dir=cache_dir,
        training_config=training_config,
        epoch_records=epoch_records,
        optuna_params=optuna_params,
    )

    return model, epoch_records
