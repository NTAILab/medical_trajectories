from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

import torch
import torch.nn as nn
from sklearn.model_selection import RepeatedKFold
from torch.utils.data import DataLoader, Subset, random_split

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from decoders.condition_decoder import ConditionDecoder
from decoders.condition_regression import ConditionRegressionHead
from decoders.index_decoder import IndexPredictionHeads
from decoders.medical_output_decoder import MedicalOutputHeads
from encoders.medical_sequence_encoder import MedicalTokenEncoders
from medical_transformer.cross_attention_backbone import (
    DualStreamCrossAttentionBackbone,
)
from medical_transformer.medical_transformer_wrapper import TransformerWrapper
from medical_transformer.metrics import Metrics
from medical_transformer.quantization.config import QuantizerConfig
from medical_transformer.quantization.phase_a import (
    collect_condition_embeddings,
    evaluate_phase_a,
    initialize_quantizer_kmeans,
    load_quantizer,
    train_phase_a,
)
from medical_transformer.quantization.fsq import FiniteScalarQuantizer
from medical_transformer.quantization.pq import ProductQuantizer
from medical_transformer.quantization.metrics_q import cosine_similarity
from medical_transformer.quantization.reachability import (
    enumerate_joint_condition_ids,
    evaluate_discrete_state_coverage,
)
from medical_transformer.quantization.rvq import ResidualVectorQuantizer
from medical_transformer.trajectory_backbone import InterleavedBackbone
from structures.token_layout import TokenIdLayout


@dataclass
class TrainConfig:
    architecture: Literal[
        "interleaved",
        "dual_cross",
        "dual_cross_rvq",
        "dual_cross_regression",
        "dual_cross_pq",
        "dual_cross_fsq",
    ] = "interleaved"
    d_model: int = 32
    nhead: int = 8
    num_layers: int = 4
    ff_multiplier: float = 2.0
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    num_epochs: int = 10
    max_grad_norm: float = 1.0
    cabinet_loss_weight: float = 1.0
    condition_loss_weight: float = 1.0
    rvq_codebook_size: int = 512
    rvq_num_codebooks: int = 8
    rvq_beta: float = 0.25
    pq_codebook_size: int = 256
    pq_num_subspaces: int = 8
    pq_beta: float = 0.25
    pq_use_rotation: bool = False
    fsq_latent_dim: int = 8
    fsq_levels: int = 5
    quantizer_ckpt: str | None = None
    freeze_quantizer: bool = True
    freeze_encoder: bool = True
    index_prediction: Literal["parallel", "ar_depth"] = "parallel"
    index_loss_weight: float = 1.0
    regression_loss_weight: float = 1.0
    phase_a_epochs: int = 2

    @property
    def ff_dim(self) -> int:
        return int(self.d_model * self.ff_multiplier)

    def validate(self) -> None:
        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})"
            )
        if self.architecture == "dual_cross_rvq":
            if self.rvq_codebook_size < 2:
                raise ValueError("rvq_codebook_size must be >= 2")
            if self.rvq_num_codebooks < 1:
                raise ValueError("rvq_num_codebooks must be >= 1")
        if self.architecture == "dual_cross_pq":
            if self.pq_codebook_size < 2:
                raise ValueError("pq_codebook_size must be >= 2")
            if self.pq_num_subspaces < 1:
                raise ValueError("pq_num_subspaces must be >= 1")
            if self.d_model % self.pq_num_subspaces != 0:
                raise ValueError(
                    f"pq_num_subspaces ({self.pq_num_subspaces}) must divide "
                    f"d_model ({self.d_model})"
                )
        if self.architecture == "dual_cross_fsq":
            if self.fsq_latent_dim < 1:
                raise ValueError("fsq_latent_dim must be >= 1")
            if self.fsq_levels < 2:
                raise ValueError("fsq_levels must be >= 2")
        if self.phase_a_epochs < 0:
            raise ValueError(f"phase_a_epochs must be >= 0, got {self.phase_a_epochs}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        valid = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in valid})

    def loss_kwargs(self) -> dict[str, float]:
        return {
            "cabinet_loss_weight": self.cabinet_loss_weight,
            "condition_loss_weight": self.condition_loss_weight,
            "index_loss_weight": self.index_loss_weight,
            "regression_loss_weight": self.regression_loss_weight,
        }

    def train_kwargs(self) -> dict[str, float]:
        return {
            "max_grad_norm": self.max_grad_norm,
            **self.loss_kwargs(),
        }


@dataclass
class DataSplit:
    train_dataset: Subset
    val_dataset: Subset
    feature_cardinalities: list[int]
    condition_pad_ids: torch.Tensor
    num_cabinets: int
    cabinet_vocab_size: int
    token_layout: TokenIdLayout
    max_seq_len: int
    max_conditions_len: int
    max_cabinets_len: int


@dataclass
class DataBundle(DataSplit):
    train_loader: DataLoader
    val_loader: DataLoader


@dataclass
class TrainingState:
    optimizer: torch.optim.AdamW
    train_metrics: Metrics
    val_metrics: Metrics


def _make_data_split(
    dataset: MedicalSequenceDataset,
    train_dataset: Subset,
    val_dataset: Subset,
) -> DataSplit:
    feature_cardinalities = dataset.get_condition_feature_vocab_sizes()
    token_layout = dataset.token_layout
    condition_pad_ids = torch.tensor(
        dataset.get_condition_pad_token_ids(),
        dtype=torch.long,
    )
    return DataSplit(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        feature_cardinalities=feature_cardinalities,
        condition_pad_ids=condition_pad_ids,
        num_cabinets=dataset.num_cabinets,
        cabinet_vocab_size=token_layout.cabinet_vocab_size,
        token_layout=token_layout,
        max_seq_len=dataset.max_conditions_len + dataset.max_cabinets_len,
        max_conditions_len=dataset.max_conditions_len,
        max_cabinets_len=dataset.max_cabinets_len,
    )


def prepare_data_split(
    dataset: MedicalSequenceDataset,
    *,
    val_ratio: float = 0.2,
    seed: int = 0,
) -> DataSplit:
    train_size = int((1.0 - val_ratio) * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=generator
    )
    return _make_data_split(dataset, train_dataset, val_dataset)


def data_split_from_indices(
    dataset: MedicalSequenceDataset,
    train_indices: Sequence[int],
    val_indices: Sequence[int],
) -> DataSplit:
    return _make_data_split(
        dataset,
        Subset(dataset, list(train_indices)),
        Subset(dataset, list(val_indices)),
    )


def iter_repeated_kfold_splits(
    dataset: MedicalSequenceDataset,
    *,
    n_folds: int,
    n_repeats: int,
    seed: int = 0,
    sample_indices: Sequence[int] | None = None,
) -> Iterator[tuple[int, int, DataSplit]]:
    """Yield ``(repeat_idx, fold_idx, split)`` from sklearn ``RepeatedKFold``."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
    pool = list(range(len(dataset))) if sample_indices is None else list(sample_indices)
    if len(set(pool)) != len(pool):
        raise ValueError("sample_indices must be unique")
    if any(index < 0 or index >= len(dataset) for index in pool):
        raise ValueError("sample_indices contain an out-of-range index")
    n_samples = len(pool)
    if n_samples < n_folds:
        raise ValueError(f"dataset length ({n_samples}) must be >= n_folds ({n_folds})")

    splitter = RepeatedKFold(
        n_splits=n_folds,
        n_repeats=n_repeats,
        random_state=seed,
    )
    for split_idx, (train_idx, val_idx) in enumerate(splitter.split(pool)):
        repeat_idx = split_idx // n_folds
        fold_idx = split_idx % n_folds
        yield (
            repeat_idx,
            fold_idx,
            data_split_from_indices(
                dataset,
                [pool[index] for index in train_idx],
                [pool[index] for index in val_idx],
            ),
        )


def make_data_bundle(
    data_split: DataSplit,
    *,
    batch_size: int,
    num_workers: int = 0,
) -> DataBundle:
    return DataBundle(
        train_dataset=data_split.train_dataset,
        val_dataset=data_split.val_dataset,
        feature_cardinalities=data_split.feature_cardinalities,
        condition_pad_ids=data_split.condition_pad_ids,
        num_cabinets=data_split.num_cabinets,
        cabinet_vocab_size=data_split.cabinet_vocab_size,
        token_layout=data_split.token_layout,
        max_seq_len=data_split.max_seq_len,
        max_conditions_len=data_split.max_conditions_len,
        max_cabinets_len=data_split.max_cabinets_len,
        train_loader=DataLoader(
            data_split.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        ),
        val_loader=DataLoader(
            data_split.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    )


def build_model(
    config: TrainConfig,
    data: DataSplit,
    device: torch.device,
) -> TransformerWrapper:
    config.validate()

    token_encoders = MedicalTokenEncoders(
        feature_cardinalities=data.feature_cardinalities,
        num_cabinets=data.cabinet_vocab_size,
        d_model=config.d_model,
        token_layout=data.token_layout,
    )
    output_heads = MedicalOutputHeads(
        d_model=config.d_model,
        feature_cardinalities=data.feature_cardinalities,
        num_cabinets=data.cabinet_vocab_size,
    )

    if config.architecture == "interleaved":
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            batch_first=True,
            activation="relu",
        )
        transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.num_layers,
        )
        backbone = InterleavedBackbone(
            transformer,
            d_model=config.d_model,
            max_seq_len=data.max_seq_len,
            use_causal_mask=True,
        )
    elif config.architecture in (
        "dual_cross",
        "dual_cross_rvq",
        "dual_cross_regression",
        "dual_cross_pq",
        "dual_cross_fsq",
    ):
        backbone = DualStreamCrossAttentionBackbone(
            d_model=config.d_model,
            nhead=config.nhead,
            num_layers=config.num_layers,
            ff_dim=config.ff_dim,
            max_conditions_len=data.max_conditions_len,
            max_cabinets_len=data.max_cabinets_len,
            dropout=config.dropout,
        )
    else:
        raise ValueError(f"Unknown architecture: {config.architecture}")

    quantizer = None
    index_heads = None
    regression_head = None
    if config.architecture == "dual_cross_rvq":
        quantizer_config = QuantizerConfig(
            kind="rvq",
            dim=config.d_model,
            codebook_size=config.rvq_codebook_size,
            num_factors=config.rvq_num_codebooks,
            commitment_beta=config.rvq_beta,
        )
        if config.quantizer_ckpt:
            quantizer, loaded_config = load_quantizer(
                config.quantizer_ckpt, device=device
            )
            _validate_quantizer_checkpoint(loaded_config, quantizer_config)
        else:
            quantizer = ResidualVectorQuantizer.from_config(quantizer_config)
        index_heads = IndexPredictionHeads(
            d_model=config.d_model,
            codebook_size=config.rvq_codebook_size,
            num_codebooks=config.rvq_num_codebooks,
            mode=config.index_prediction,
            brick_dim=config.d_model,
            dropout=config.dropout,
        )
    elif config.architecture == "dual_cross_pq":
        quantizer_config = QuantizerConfig(
            kind="pq",
            dim=config.d_model,
            codebook_size=config.pq_codebook_size,
            num_factors=config.pq_num_subspaces,
            commitment_beta=config.pq_beta,
            use_rotation=config.pq_use_rotation,
        )
        if config.quantizer_ckpt:
            quantizer, loaded_config = load_quantizer(
                config.quantizer_ckpt, device=device
            )
            _validate_quantizer_checkpoint(loaded_config, quantizer_config)
        else:
            quantizer = ProductQuantizer.from_config(quantizer_config)
        index_heads = IndexPredictionHeads(
            d_model=config.d_model,
            codebook_size=config.pq_codebook_size,
            num_codebooks=config.pq_num_subspaces,
            mode=config.index_prediction,
            brick_dim=config.d_model // config.pq_num_subspaces,
            dropout=config.dropout,
        )
    elif config.architecture == "dual_cross_fsq":
        quantizer_config = QuantizerConfig(
            kind="fsq",
            dim=config.d_model,
            codebook_size=config.fsq_levels,
            num_factors=config.fsq_latent_dim,
        )
        if config.quantizer_ckpt:
            quantizer, loaded_config = load_quantizer(
                config.quantizer_ckpt, device=device
            )
            _validate_quantizer_checkpoint(loaded_config, quantizer_config)
        else:
            quantizer = FiniteScalarQuantizer.from_config(quantizer_config)
        index_heads = IndexPredictionHeads(
            d_model=config.d_model,
            codebook_size=config.fsq_levels,
            num_codebooks=config.fsq_latent_dim,
            mode=config.index_prediction,
            brick_dim=1,
            dropout=config.dropout,
        )
    elif config.architecture == "dual_cross_regression":
        regression_head = ConditionRegressionHead(d_model=config.d_model)

    vector_readout = None
    if quantizer is not None or regression_head is not None:
        vector_readout = ConditionDecoder(
            d_model=config.d_model,
            feature_cardinalities=data.feature_cardinalities,
        )

    return TransformerWrapper(
        token_encoders=token_encoders,
        backbone=backbone,
        output_heads=output_heads,
        quantizer=quantizer,
        index_heads=index_heads,
        regression_head=regression_head,
        vector_readout=vector_readout,
        freeze_quantizer=config.freeze_quantizer,
        freeze_encoder=config.freeze_encoder,
        index_loss_weight=config.index_loss_weight,
        regression_loss_weight=config.regression_loss_weight,
    ).to(device)


def _validate_quantizer_checkpoint(
    loaded: QuantizerConfig,
    expected: QuantizerConfig,
) -> None:
    """Fail before constructing index heads with incompatible checkpoint shapes."""
    structural_fields = ["kind", "dim", "codebook_size", "num_factors"]
    if loaded.kind == "pq" or expected.kind == "pq":
        structural_fields.append("use_rotation")
    mismatches = [
        f"{field}: checkpoint={getattr(loaded, field)!r}, config={getattr(expected, field)!r}"
        for field in structural_fields
        if getattr(loaded, field) != getattr(expected, field)
    ]
    if mismatches:
        raise ValueError(
            "quantizer checkpoint is incompatible with TrainConfig: "
            + "; ".join(mismatches)
        )


def create_training_state(
    model: TransformerWrapper,
    config: TrainConfig,
    data: DataSplit,
    device: torch.device,
    *,
    track_rollout: bool,
) -> TrainingState:
    track_codebook = config.architecture in (
        "dual_cross_rvq",
        "dual_cross_pq",
        "dual_cross_fsq",
    )
    track_embedding = config.architecture == "dual_cross_regression"
    codebook_kwargs: dict[str, Any] = {}
    if config.architecture == "dual_cross_rvq":
        codebook_kwargs = {
            "track_codebook": True,
            "codebook_size": config.rvq_codebook_size,
            "num_codebooks": config.rvq_num_codebooks,
        }
    elif config.architecture == "dual_cross_pq":
        codebook_kwargs = {
            "track_codebook": True,
            "codebook_size": config.pq_codebook_size,
            "num_codebooks": config.pq_num_subspaces,
        }
    elif config.architecture == "dual_cross_fsq":
        codebook_kwargs = {
            "track_codebook": True,
            "codebook_size": config.fsq_levels,
            "num_codebooks": config.fsq_latent_dim,
        }
    elif track_embedding:
        codebook_kwargs = {"track_embedding": True}
    return TrainingState(
        optimizer=torch.optim.AdamW(
            [param for param in model.parameters() if param.requires_grad],
            lr=config.lr,
            weight_decay=config.weight_decay,
        ),
        train_metrics=Metrics(
            num_cabinets=data.cabinet_vocab_size,
            feature_cardinalities=data.feature_cardinalities,
            cabinet_token_offset=data.token_layout.cabinet_offset,
            condition_feature_offsets=list(data.token_layout.feature_offsets),
            **codebook_kwargs,
        ).to(device),
        val_metrics=Metrics(
            num_cabinets=data.cabinet_vocab_size,
            feature_cardinalities=data.feature_cardinalities,
            cabinet_token_offset=data.token_layout.cabinet_offset,
            condition_feature_offsets=list(data.token_layout.feature_offsets),
            track_rollout=track_rollout,
            **codebook_kwargs,
        ).to(device),
    )


@torch.no_grad()
def evaluate_codebook_condition_space(
    model: TransformerWrapper,
    data: DataSplit | DataBundle,
    device: torch.device,
    *,
    max_combinations: int = 100_000,
    max_states: int = 100_000,
) -> dict[str, Any]:
    """Exhaustively diagnose all valid joint conditions for a small schema."""
    if not model.uses_codebook_conditions or model.quantizer is None:
        raise ValueError("condition-space diagnostics require a codebook model")
    was_training = model.training
    model.eval()
    try:
        states = enumerate_joint_condition_ids(
            data.feature_cardinalities,
            feature_offsets=list(data.token_layout.feature_offsets),
            device=device,
            max_states=max_states,
        )
        targets = model.token_encoders.encode_conditions(states)
        codebook_size = int(model.quantizer.codebook_size)
        num_factors = int(model.quantizer.num_codebooks)
        report = evaluate_discrete_state_coverage(
            model.quantizer,
            targets,
            codebook_size=codebook_size,
            num_factors=num_factors,
            max_combinations=max_combinations,
        )
        teacher_indices = model.quantizer.encode(targets)
        oracle_vectors = model.quantizer.decode(teacher_indices)
        report["oracle_readout_condition_acc"] = float(
            model.condition_accuracy_from_vectors(
                oracle_vectors,
                states,
                torch.ones(states.size(0), dtype=torch.bool, device=device),
            )
        )
        return report
    finally:
        model.train(was_training)


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


def train_one_epoch(
    model: TransformerWrapper,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    metrics: Metrics,
    *,
    max_grad_norm: float = 1.0,
    cabinet_loss_weight: float = 1.0,
    condition_loss_weight: float = 1.0,
    index_loss_weight: float = 1.0,
    regression_loss_weight: float = 1.0,
) -> Metrics:
    model.train()
    metrics.reset()

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()

        losses = model.compute_losses(
            batch,
            cabinet_loss_weight=cabinet_loss_weight,
            condition_loss_weight=condition_loss_weight,
            index_loss_weight=index_loss_weight,
            regression_loss_weight=regression_loss_weight,
        )
        loss = losses["loss"]
        loss.backward()

        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        metrics.update_batch(batch, losses)

    return metrics


@torch.no_grad()
def evaluate(
    model: TransformerWrapper,
    loader: DataLoader,
    device: torch.device,
    metrics: Metrics,
    *,
    condition_pad_ids: torch.Tensor | None = None,
    cabinet_loss_weight: float = 1.0,
    condition_loss_weight: float = 1.0,
    index_loss_weight: float = 1.0,
    regression_loss_weight: float = 1.0,
) -> Metrics:
    model.eval()
    metrics.reset()

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        losses = model.compute_losses(
            batch,
            cabinet_loss_weight=cabinet_loss_weight,
            condition_loss_weight=condition_loss_weight,
            index_loss_weight=index_loss_weight,
            regression_loss_weight=regression_loss_weight,
        )

        rollout_cabinets = None
        rollout_conditions = None
        rollout_embedding_cosine = None
        oracle_index_rollout_cabinets = None
        oracle_index_rollout_embedding_cosine = None
        if metrics.track_rollout and condition_pad_ids is not None:
            generated = model.generate(
                initial_conditions=batch["conditions"][:, 0, :],
                max_steps=batch["cabinets"].size(1),
                condition_pad_ids=condition_pad_ids.to(device),
            )
            rollout_cabinets = generated["cabinets"]
            rollout_conditions = generated["conditions"]
            generated_embeddings = generated.get("condition_embeddings")
            if generated_embeddings is not None:
                target_embeddings = model.token_encoders.encode_conditions(
                    batch["conditions"]
                )
                rollout_embedding_cosine = float(
                    cosine_similarity(
                        target_embeddings[:, 1:, :],
                        generated_embeddings[:, 1:, :],
                        mask=batch["condition_mask"][:, 1:],
                    )
                )
            if metrics.track_codebook:
                oracle_generated = model.generate(
                    initial_conditions=batch["conditions"][:, 0, :],
                    max_steps=batch["cabinets"].size(1),
                    condition_pad_ids=condition_pad_ids.to(device),
                    oracle_conditions=batch["conditions"][:, 1:, :],
                )
                oracle_index_rollout_cabinets = oracle_generated["cabinets"]
                oracle_index_embeddings = oracle_generated["condition_embeddings"]
                target_embeddings = model.token_encoders.encode_conditions(
                    batch["conditions"]
                )
                oracle_index_rollout_embedding_cosine = float(
                    cosine_similarity(
                        target_embeddings[:, 1:, :],
                        oracle_index_embeddings[:, 1:, :],
                        mask=batch["condition_mask"][:, 1:],
                    )
                )

        metrics.update_batch(
            batch,
            losses,
            rollout_cabinets=rollout_cabinets,
            rollout_conditions=rollout_conditions,
            rollout_embedding_cosine=rollout_embedding_cosine,
            oracle_index_rollout_cabinets=oracle_index_rollout_cabinets,
            oracle_index_rollout_embedding_cosine=(
                oracle_index_rollout_embedding_cosine
            ),
        )

    return metrics


def run_training_epochs(
    model: TransformerWrapper,
    data: DataBundle,
    config: TrainConfig,
    device: torch.device,
    state: TrainingState,
    *,
    after_epoch: Callable[[int, Metrics, Metrics], None] | None = None,
) -> list[dict[str, Any]]:
    loss_kwargs = config.loss_kwargs()
    epoch_records: list[dict[str, Any]] = []

    for epoch in range(1, config.num_epochs + 1):
        train_one_epoch(
            model,
            data.train_loader,
            state.optimizer,
            device,
            metrics=state.train_metrics,
            **config.train_kwargs(),
        )
        evaluate(
            model,
            data.val_loader,
            device,
            metrics=state.val_metrics,
            condition_pad_ids=data.condition_pad_ids,
            **loss_kwargs,
        )

        if after_epoch is not None:
            after_epoch(epoch, state.train_metrics, state.val_metrics)

        record: dict[str, Any] = {"epoch": epoch}
        record.update(state.train_metrics.flatten(prefix="train_"))
        record.update(state.val_metrics.flatten(prefix="val_"))
        epoch_records.append(record)

    return epoch_records


def warmup_codebook_if_needed(
    model: TransformerWrapper,
    data: DataBundle,
    config: TrainConfig,
    device: torch.device,
    *,
    rng_seed: int = 0,
) -> dict[str, Any] | None:
    """Fit codebook / FSQ projections on encoder outputs before index-head training."""
    if not model.uses_codebook_conditions or model.quantizer is None:
        return None
    if config.quantizer_ckpt is not None or config.phase_a_epochs < 1:
        return None
    embeddings = collect_condition_embeddings(
        model.token_encoders, data.train_loader, device=device
    )
    if embeddings.size(0) < 2:
        raise ValueError("need at least 2 valid condition embeddings for phase A")
    for param in model.quantizer.parameters():
        param.requires_grad = True
    if not isinstance(model.quantizer, FiniteScalarQuantizer):
        initialize_quantizer_kmeans(model.quantizer, embeddings, rng_seed=rng_seed)
    train_phase_a(
        model.quantizer,
        embeddings,
        num_epochs=config.phase_a_epochs,
        device=device,
        rng_seed=rng_seed,
    )
    if config.freeze_quantizer:
        model.quantizer.eval()
        for param in model.quantizer.parameters():
            param.requires_grad = False
    validation_embeddings = collect_condition_embeddings(
        model.token_encoders,
        data.val_loader,
        device=device,
    )
    return {
        "train": evaluate_phase_a(model.quantizer, embeddings),
        "validation": evaluate_phase_a(
            model.quantizer,
            validation_embeddings,
        ),
    }


def train_model(
    model: TransformerWrapper,
    data: DataBundle,
    config: TrainConfig,
    device: torch.device,
    *,
    track_rollout: bool = True,
    rng_seed: int = 0,
) -> list[dict[str, Any]]:
    model.phase_a_report = warmup_codebook_if_needed(
        model,
        data,
        config,
        device,
        rng_seed=rng_seed,
    )
    state = create_training_state(
        model, config, data, device, track_rollout=track_rollout
    )
    return run_training_epochs(model, data, config, device, state)
