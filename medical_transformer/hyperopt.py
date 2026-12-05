from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Callable, Literal

import optuna
import torch
from optuna.pruners import MedianPruner
from optuna.trial import TrialState

from medical_transformer.metrics import Metrics
from medical_transformer.train import (
    DataSplit,
    TrainConfig,
    build_model,
    create_training_state,
    make_data_bundle,
    run_training_epochs,
    warmup_codebook_if_needed,
)

logger = logging.getLogger(__name__)

# Same floor as the promotion gate. Rollout HPO must not spend epochs on a
# quantizer that cannot represent the encoder vector.
MIN_PHASE_A_COSINE = 0.95
# Discrete dual-cross keeps about 0.54 cabinet accuracy when the true past is
# shown. A constant frequent cabinet scores about 0.34 and must not win.
MIN_TEACHER_CABINET_ACC = 0.45

ObjectiveMetric = Literal["val_loss", "val_cabinet_rollout_acc"]
ArchitectureName = Literal[
    "interleaved",
    "dual_cross",
    "dual_cross_rvq",
    "dual_cross_regression",
    "dual_cross_pq",
    "dual_cross_fsq",
]


def suggest_train_config(
    trial: optuna.Trial,
    *,
    num_epochs: int,
    architecture: ArchitectureName = "interleaved",
) -> TrainConfig:
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    valid_nheads = [n for n in (2, 4, 8) if d_model % n == 0]
    nhead = trial.suggest_categorical("nhead", valid_nheads)

    codebook_search = architecture in (
        "dual_cross_rvq",
        "dual_cross_pq",
        "dual_cross_fsq",
    )
    cabinet_weight_low = 1.0 if codebook_search else 0.5
    config_kwargs: dict[str, Any] = {
        "architecture": architecture,
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": trial.suggest_int("num_layers", 2, 6),
        "ff_multiplier": trial.suggest_categorical("ff_multiplier", [2.0, 4.0]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "num_epochs": num_epochs,
        "max_grad_norm": trial.suggest_float("max_grad_norm", 0.5, 2.0),
        "cabinet_loss_weight": trial.suggest_float(
            "cabinet_loss_weight", cabinet_weight_low, 2.0
        ),
        "condition_loss_weight": trial.suggest_float("condition_loss_weight", 0.5, 2.0),
    }
    if architecture == "dual_cross_rvq":
        config_kwargs.update(
            rvq_codebook_size=trial.suggest_categorical(
                "rvq_codebook_size", [4, 8, 16, 32]
            ),
            rvq_num_codebooks=trial.suggest_int("rvq_num_codebooks", 2, 4),
            rvq_beta=trial.suggest_float("rvq_beta", 0.1, 0.5),
            index_loss_weight=trial.suggest_float("index_loss_weight", 0.5, 2.0),
            index_prediction="parallel",
        )
    elif architecture == "dual_cross_regression":
        config_kwargs["regression_loss_weight"] = trial.suggest_float(
            "regression_loss_weight", 0.5, 2.0
        )
    elif architecture == "dual_cross_pq":
        divisors = [m for m in (2, 4, 8, 16) if d_model % m == 0]
        if not divisors:
            raise ValueError(f"no PQ subspace count divides d_model={d_model}")
        config_kwargs.update(
            pq_codebook_size=trial.suggest_categorical(
                "pq_codebook_size", [4, 8, 16, 32]
            ),
            pq_num_subspaces=trial.suggest_categorical("pq_num_subspaces", divisors),
            pq_beta=trial.suggest_float("pq_beta", 0.1, 0.5),
            pq_use_rotation=trial.suggest_categorical("pq_use_rotation", [False, True]),
            index_loss_weight=trial.suggest_float("index_loss_weight", 0.5, 2.0),
            index_prediction="parallel",
        )
    elif architecture == "dual_cross_fsq":
        config_kwargs.update(
            fsq_latent_dim=trial.suggest_categorical("fsq_latent_dim", [4, 6, 8]),
            fsq_levels=trial.suggest_categorical("fsq_levels", [3, 5, 7]),
            index_loss_weight=trial.suggest_float("index_loss_weight", 0.5, 2.0),
            index_prediction="parallel",
        )
    return TrainConfig(**config_kwargs)


def reject_weak_phase_a(
    trial: optuna.Trial,
    report: dict[str, Any] | None,
    minimum_cosine: float | None,
) -> None:
    """Prune a trial before transformer training when Phase A cannot pass the gate."""
    if minimum_cosine is None or report is None:
        return
    cosine = float(report["validation"]["cosine"])
    trial.set_user_attr("phase_a_val_cosine", cosine)
    if cosine < minimum_cosine:
        logger.info(
            "pruning trial %s: phase A validation cosine %.4f < %.4f",
            trial.number,
            cosine,
            minimum_cosine,
        )
        raise optuna.TrialPruned()


def reject_weak_cabinet_accuracy(
    trial: optuna.Trial,
    cabinet_acc: float,
    minimum_accuracy: float | None,
) -> None:
    """Drop a finished trial whose cabinet head collapsed below the discrete model."""
    if minimum_accuracy is None:
        return
    trial.set_user_attr("last_cabinet_acc", cabinet_acc)
    if cabinet_acc < minimum_accuracy:
        logger.info(
            "pruning trial %s: last-epoch cabinet accuracy %.4f < %.4f",
            trial.number,
            cabinet_acc,
            minimum_accuracy,
        )
        raise optuna.TrialPruned()


def select_trial_value(
    best_value: float,
    last_value: float,
    *,
    uses_codebook: bool,
) -> float:
    """Score a codebook trial on its last epoch.

    The published cross-validation also keeps the last epoch. The best epoch
    in the middle can be a spike that the final train does not repeat.
    """
    if uses_codebook:
        return last_value
    return best_value


def _objective_value(
    val_metrics: dict[str, Any],
    objective_metric: ObjectiveMetric,
) -> float:
    if objective_metric == "val_loss":
        return float(val_metrics["loss"])

    rollout_acc = val_metrics.get("cabinet_rollout_acc")
    if rollout_acc is None:
        raise ValueError("cabinet_rollout_acc requires track_rollout=True")
    return -float(rollout_acc)


def create_objective(
    data_split: DataSplit,
    device: torch.device,
    *,
    num_epochs: int = 5,
    objective_metric: ObjectiveMetric = "val_loss",
    track_rollout: bool = False,
    architecture: ArchitectureName = "interleaved",
    phase_a_epochs: int | None = None,
    min_phase_a_cosine: float | None = None,
    min_teacher_cabinet_acc: float | None = None,
    seed: int = 0,
) -> Callable[[optuna.Trial], float]:
    def objective(trial: optuna.Trial) -> float:
        # Optuna's sampler seed only stabilizes suggestions. Model
        # initialization, dropout and DataLoader shuffling use torch's RNG.
        trial_seed = seed + trial.number
        torch.manual_seed(trial_seed)
        config = suggest_train_config(
            trial,
            num_epochs=num_epochs,
            architecture=architecture,
        )
        if phase_a_epochs is not None:
            config = replace(config, phase_a_epochs=phase_a_epochs)
        data = make_data_bundle(data_split, batch_size=config.batch_size)
        model = build_model(config, data, device)
        phase_a_report = warmup_codebook_if_needed(
            model,
            data,
            config,
            device,
            rng_seed=trial_seed,
        )
        if (
            model.uses_codebook_conditions
            and min_phase_a_cosine is not None
            and phase_a_report is None
        ):
            logger.info(
                "pruning trial %s: codebook model produced no phase A report",
                trial.number,
            )
            raise optuna.TrialPruned()
        reject_weak_phase_a(trial, phase_a_report, min_phase_a_cosine)
        state = create_training_state(
            model, config, data, device, track_rollout=track_rollout
        )

        best_value = float("inf")
        last_value = float("inf")
        last_cabinet_acc = -1.0

        def after_epoch(
            epoch: int,
            _train_metrics: Metrics,
            val_metrics_obj: Metrics,
        ) -> None:
            nonlocal best_value, last_value, last_cabinet_acc
            metrics = val_metrics_obj.compute()
            # The final train keeps the last epoch, so an early spike must not
            # hide a later collapse to a constant cabinet.
            last_cabinet_acc = float(metrics["cabinet_acc"])
            value = _objective_value(metrics, objective_metric)
            last_value = value
            best_value = min(best_value, value)
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        run_training_epochs(
            model,
            data,
            config,
            device,
            state,
            after_epoch=after_epoch,
        )
        if model.uses_codebook_conditions:
            reject_weak_cabinet_accuracy(
                trial, last_cabinet_acc, min_teacher_cabinet_acc
            )
        return select_trial_value(
            best_value,
            last_value,
            uses_codebook=model.uses_codebook_conditions,
        )

    return objective


def pruner_for(architecture: str, num_epochs: int) -> MedianPruner:
    """Keep intermediate pruning for the discrete model only.

    A constant cabinet scores a high free-run accuracy from epoch 1. The
    median pruner would then drop slower trials that are still learning,
    and the cabinet-accuracy check would later drop the constant ones too.
    """
    warmup_steps = 1
    if architecture in ("dual_cross_rvq", "dual_cross_pq", "dual_cross_fsq"):
        warmup_steps = num_epochs + 1
    return MedianPruner(n_startup_trials=3, n_warmup_steps=warmup_steps)


def run_hyperparameter_search(
    data_split: DataSplit,
    device: torch.device,
    *,
    n_trials: int = 20,
    num_epochs: int = 5,
    objective_metric: ObjectiveMetric = "val_loss",
    track_rollout: bool = False,
    study_name: str = "medical_transformer",
    seed: int = 0,
    show_progress_bar: bool = True,
    architecture: ArchitectureName = "interleaved",
    phase_a_epochs: int | None = None,
    min_phase_a_cosine: float | None = MIN_PHASE_A_COSINE,
    min_teacher_cabinet_acc: float | None = MIN_TEACHER_CABINET_ACC,
) -> optuna.Study:
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = pruner_for(architecture, num_epochs)

    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(
        create_objective(
            data_split,
            device,
            num_epochs=num_epochs,
            objective_metric=objective_metric,
            track_rollout=track_rollout,
            architecture=architecture,
            phase_a_epochs=phase_a_epochs,
            min_phase_a_cosine=min_phase_a_cosine,
            min_teacher_cabinet_acc=min_teacher_cabinet_acc,
            seed=seed,
        ),
        n_trials=n_trials,
        show_progress_bar=show_progress_bar,
    )
    return study


def train_config_from_params(
    params: dict[str, Any],
    *,
    num_epochs: int,
    architecture: ArchitectureName = "interleaved",
) -> TrainConfig:
    return TrainConfig.from_dict(
        {**params, "num_epochs": num_epochs, "architecture": architecture}
    )


def train_config_from_study(
    study: optuna.Study,
    *,
    num_epochs: int,
    architecture: ArchitectureName = "interleaved",
) -> TrainConfig:
    best_trial = study.best_trial
    if best_trial.state != TrialState.COMPLETE:
        raise ValueError("Study has no completed best trial")

    return train_config_from_params(
        dict(best_trial.params),
        num_epochs=num_epochs,
        architecture=architecture,
    )
