"""Properties every architecture must satisfy, checked on the full wrapper.

- causality: the prediction for a step never sees its own target or later tokens;
- padding: padded positions and other rows of the batch do not change outputs;
- losses: equal a manual cross-entropy over valid positions only;
- learning: a tiny batch can be overfit;
- frozen modules stay frozen;
- generation: incremental decoding agrees with the teacher-forced forward pass.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from medical_transformer.train import TrainConfig, build_model, prepare_data_split

ARCHITECTURES = (
    "interleaved",
    "dual_cross",
    "dual_cross_rvq",
    "dual_cross_pq",
    "dual_cross_fsq",
    "dual_cross_regression",
)
DISCRETE = ("interleaved", "dual_cross")
VECTOR = tuple(a for a in ARCHITECTURES if a not in DISCRETE)


def _config(architecture: str, **overrides) -> TrainConfig:
    return TrainConfig(
        architecture=architecture,
        d_model=32,
        nhead=4,
        num_layers=2,
        dropout=0.0,
        rvq_codebook_size=16,
        rvq_num_codebooks=2,
        pq_codebook_size=16,
        pq_num_subspaces=4,
        fsq_latent_dim=4,
        fsq_levels=3,
        **overrides,
    )


@pytest.fixture(scope="module")
def data():
    generator = make_generator(DatasetGenerationConfig(n_sequences=24, max_steps=8))
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=24, max_steps=8
    )
    split = prepare_data_split(dataset, seed=0)
    items = [dataset[i] for i in range(len(dataset))]
    items.sort(key=lambda item: -int(item["cabinet_mask"].sum()))
    short = [item for item in items if 3 <= int(item["cabinet_mask"].sum()) < 8]
    chosen = items[:4] + short[-2:]
    assert len(chosen) == 6
    batch = {
        key: torch.stack([item[key] for item in chosen])
        for key in (
            "conditions",
            "cabinets",
            "condition_mask",
            "cabinet_mask",
            "padding_mask",
        )
    }
    return split, batch


def _model(architecture: str, split, seed: int = 0, **overrides):
    torch.manual_seed(seed)
    model = build_model(_config(architecture, **overrides), split, torch.device("cpu"))
    return model.eval()


def _forward(model, batch) -> dict:
    with torch.no_grad():
        return model(
            conditions=batch["conditions"],
            cabinets=batch["cabinets"],
            padding_mask=batch["padding_mask"],
            condition_mask=batch["condition_mask"],
            cabinet_mask=batch["cabinet_mask"],
        )


def _clone(batch) -> dict:
    return {key: value.clone() for key, value in batch.items()}


def _other_cabinet(split, token: torch.Tensor) -> torch.Tensor:
    layout = split.token_layout
    local = token - layout.cabinet_offset
    return layout.cabinet_offset + (local % split.num_cabinets) + 1


def _other_condition(split, tokens: torch.Tensor) -> torch.Tensor:
    layout = split.token_layout
    out = tokens.clone()
    for i, offset in enumerate(layout.feature_offsets):
        n_states = layout.feature_local_vocab_size(i) - 1
        out[..., i] = offset + (tokens[..., i] - offset + 1) % n_states
    return out


def _cabinet_steps(batch, row: int = 0) -> int:
    return int(batch["cabinet_mask"][row].sum())


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_cabinet_prediction_never_sees_its_target(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    base = _forward(model, batch)
    steps = _cabinet_steps(batch)
    assert steps >= 4
    for t in range(steps):
        changed = _clone(batch)
        changed["cabinets"][0, t:steps] = _other_cabinet(
            split, changed["cabinets"][0, t:steps]
        )
        changed["conditions"][0, t + 1 : steps + 1] = _other_condition(
            split, changed["conditions"][0, t + 1 : steps + 1]
        )
        out = _forward(model, changed)
        torch.testing.assert_close(
            out["cabinet_logits"][0, : t + 1], base["cabinet_logits"][0, : t + 1]
        )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_condition_prediction_never_sees_its_target(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    base = _forward(model, batch)
    steps = _cabinet_steps(batch)
    for t in range(steps):
        changed = _clone(batch)
        changed["conditions"][0, t + 1 : steps + 1] = _other_condition(
            split, changed["conditions"][0, t + 1 : steps + 1]
        )
        changed["cabinets"][0, t + 1 : steps] = _other_cabinet(
            split, changed["cabinets"][0, t + 1 : steps]
        )
        out = _forward(model, changed)
        torch.testing.assert_close(
            out["next_condition_hidden"][0, : t + 1],
            base["next_condition_hidden"][0, : t + 1],
        )
        for got, want in zip(out["condition_logits"], base["condition_logits"]):
            torch.testing.assert_close(got[0, : t + 1], want[0, : t + 1])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_predictions_do_depend_on_the_past(architecture: str, data) -> None:
    """Guards the causality tests against a model that ignores its input."""
    split, batch = data
    model = _model(architecture, split)
    base = _forward(model, batch)
    t = 2
    changed = _clone(batch)
    changed["conditions"][0, t] = _other_condition(split, changed["conditions"][0, t])
    changed["cabinets"][0, t] = _other_cabinet(split, changed["cabinets"][0, t])
    out = _forward(model, changed)
    assert not torch.allclose(out["cabinet_logits"][0, t], base["cabinet_logits"][0, t])
    assert not torch.allclose(
        out["next_condition_hidden"][0, t], base["next_condition_hidden"][0, t]
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_padded_positions_do_not_change_valid_outputs(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    row = int(batch["cabinet_mask"].sum(dim=1).argmin())
    steps = _cabinet_steps(batch, row)
    assert steps < batch["cabinets"].size(1), "fixture needs a padded row"
    base = _forward(model, batch)

    changed = _clone(batch)
    changed["cabinets"][row, steps:] = split.token_layout.cabinet_offset + 1
    changed["conditions"][row, steps + 1 :] = _other_condition(
        split, changed["conditions"][row, steps + 1 :]
    )
    out = _forward(model, changed)
    torch.testing.assert_close(
        out["cabinet_logits"][row, :steps], base["cabinet_logits"][row, :steps]
    )
    torch.testing.assert_close(
        out["next_condition_hidden"][row, :steps],
        base["next_condition_hidden"][row, :steps],
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_rows_are_independent_and_padding_free_run_matches(
    architecture: str, data
) -> None:
    split, batch = data
    model = _model(architecture, split)
    base = _forward(model, batch)
    for row in range(batch["cabinets"].size(0)):
        steps = _cabinet_steps(batch, row)
        single = {
            "conditions": batch["conditions"][row : row + 1, : steps + 1],
            "cabinets": batch["cabinets"][row : row + 1, :steps],
            "condition_mask": batch["condition_mask"][row : row + 1, : steps + 1],
            "cabinet_mask": batch["cabinet_mask"][row : row + 1, :steps],
            "padding_mask": batch["padding_mask"][row : row + 1, : 2 * steps + 1],
        }
        out = _forward(model, single)
        torch.testing.assert_close(
            out["cabinet_logits"][0], base["cabinet_logits"][row, :steps]
        )
        for got, want in zip(out["condition_logits"], base["condition_logits"]):
            torch.testing.assert_close(got[0], want[row, :steps])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_outputs_are_finite_with_heavy_padding(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    short = _clone(batch)
    short["cabinet_mask"][:, 1:] = False
    short["condition_mask"][:, 2:] = False
    short["padding_mask"][:, 3:] = True
    short["cabinets"][:, 1:] = split.token_layout.cabinet_pad_global_id()
    for i in range(short["conditions"].size(-1)):
        short["conditions"][:, 2:, i] = split.token_layout.condition_pad_global_id(i)
    out = _forward(model, short)
    assert torch.isfinite(out["cabinet_logits"]).all()
    assert torch.isfinite(out["next_condition_hidden"]).all()
    with torch.no_grad():
        losses = model.compute_losses(short)
    assert torch.isfinite(losses["loss"])


@pytest.mark.parametrize("architecture", DISCRETE)
def test_losses_match_manual_cross_entropy(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    with torch.no_grad():
        losses = model.compute_losses(batch)
    layout = split.token_layout

    cabinet_mask = batch["cabinet_mask"]
    cabinet_targets = batch["cabinets"][cabinet_mask] - layout.cabinet_offset
    cabinet_ce = F.cross_entropy(
        losses["cabinet_logits"][cabinet_mask], cabinet_targets
    )
    torch.testing.assert_close(losses["cabinet_loss"], cabinet_ce)

    condition_mask = batch["condition_mask"][:, 1:]
    targets = batch["conditions"][:, 1:][condition_mask]
    per_feature = [
        F.cross_entropy(
            logits[condition_mask],
            targets[:, i] - layout.feature_offsets[i],
            reduction="sum",
        )
        for i, logits in enumerate(losses["condition_logits"])
    ]
    expected = torch.stack(per_feature).sum() / (targets.size(0) * len(per_feature))
    torch.testing.assert_close(losses["condition_loss"], expected)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_loss_ignores_padded_targets(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    with torch.no_grad():
        base = model.compute_losses(batch)
    changed = _clone(batch)
    pad = ~changed["cabinet_mask"]
    changed["cabinets"][pad] = split.token_layout.cabinet_offset + 2
    with torch.no_grad():
        out = model.compute_losses(changed)
    torch.testing.assert_close(out["cabinet_loss"], base["cabinet_loss"])
    torch.testing.assert_close(out["condition_loss"], base["condition_loss"])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_tiny_batch_can_be_overfit(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split, lr=3e-3)
    model.train()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=3e-3
    )
    first = None
    for _ in range(150):
        optimizer.zero_grad()
        losses = model.compute_losses(batch)
        target = (losses["cabinet_loss"] + losses["condition_loss"]).item()
        losses["loss"].backward()
        optimizer.step()
        if first is None:
            first = target
    assert target < 0.35 * first


@pytest.mark.parametrize("architecture", VECTOR)
def test_frozen_encoder_and_quantizer_do_not_train(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    model.train()
    frozen = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("token_encoders.condition_encoder")
        or name.startswith("quantizer")
    }
    assert frozen and not any(
        param.requires_grad
        for name, param in model.named_parameters()
        if name in frozen
    )
    assert not model.token_encoders.condition_encoder.training
    if model.quantizer is not None:
        assert not model.quantizer.training

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )
    for _ in range(3):
        optimizer.zero_grad()
        model.compute_losses(batch)["loss"].backward()
        optimizer.step()
    for name, param in model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(param, frozen[name], msg=name)


@pytest.mark.parametrize("architecture", DISCRETE)
def test_generation_matches_teacher_forced_forward(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split, seed=3)
    steps = 5
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=steps,
        condition_pad_ids=split.condition_pad_ids,
    )
    with torch.no_grad():
        out = model(generated["conditions"], generated["cabinets"])
    layout = split.token_layout
    predicted_cabinets = out["cabinet_logits"].argmax(dim=-1) + layout.cabinet_offset
    assert torch.equal(predicted_cabinets, generated["cabinets"])
    for i, logits in enumerate(out["condition_logits"]):
        predicted = logits.argmax(dim=-1) + layout.feature_offsets[i]
        assert torch.equal(predicted, generated["conditions"][:, 1:, i])


@pytest.mark.parametrize("architecture", VECTOR)
def test_vector_generation_reuses_injected_vectors(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split, seed=3)
    steps = 4
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=steps,
        condition_pad_ids=split.condition_pad_ids,
    )
    embeddings = generated["condition_embeddings"]
    assert embeddings.shape[:2] == (batch["conditions"].size(0), steps + 1)
    with torch.no_grad():
        first = model.token_encoders.encode_conditions(batch["conditions"][:, :1, :])
        cabinet = model._predict_next_cabinet_logits(
            generated["conditions"][:, :1],
            generated["cabinets"][:, :0],
            condition_embeddings=embeddings[:, :1],
        ).argmax(dim=-1)
    torch.testing.assert_close(embeddings[:, :1], first)
    assert torch.equal(
        cabinet + split.token_layout.cabinet_offset, generated["cabinets"][:, 0]
    )
    readout = model._readout_condition_ids(embeddings[:, 1:])
    assert torch.equal(readout, generated["conditions"][:, 1:])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_all_masked_losses_are_zero(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    masked = _clone(batch)
    masked["cabinet_mask"] = torch.zeros_like(batch["cabinet_mask"])
    masked["condition_mask"] = torch.zeros_like(batch["condition_mask"])
    losses = model.compute_losses(masked)
    assert losses["cabinet_loss"].detach().item() == 0.0
    assert losses["condition_loss"].detach().item() == 0.0
    assert torch.isfinite(losses["loss"].detach())
    accuracy = model.condition_accuracy_from_vectors(
        torch.zeros(2, 1, model.output_heads.cabinet_decoder.net[0].in_features),
        batch["conditions"][:2, 1:2],
        torch.zeros(2, 1, dtype=torch.bool),
    )
    assert float(accuracy) == 0.0


@pytest.mark.parametrize("architecture", DISCRETE)
def test_discrete_models_have_no_vector_readout(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    with pytest.raises(RuntimeError, match="vector readout"):
        model.condition_accuracy_from_vectors(
            torch.zeros(1, 1, 32),
            batch["conditions"][:1, 1:2],
            torch.ones(1, 1, dtype=torch.bool),
        )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_generate_rejects_bad_arguments(architecture: str, data) -> None:
    split, batch = data
    model = _model(architecture, split)
    initial = batch["conditions"][:2, 0]
    pads = split.condition_pad_ids
    with pytest.raises(ValueError, match="max_steps"):
        model.generate(initial, 0, pads)
    with pytest.raises(ValueError, match="sequence length 1"):
        model.generate(batch["conditions"][:2, :2], 1, pads)
    with pytest.raises(ValueError, match="initial_conditions"):
        model.generate(initial[0], 1, pads)
    if model.uses_injected_condition_vectors:
        with pytest.raises(ValueError, match="padding_mask"):
            model.generate(initial, 1, pads, padding_mask=batch["padding_mask"][:2])
    else:
        with pytest.raises(ValueError, match="oracle_conditions"):
            model.generate(
                initial, 1, pads, oracle_conditions=batch["conditions"][:2, 1:2]
            )
    if model.uses_codebook_conditions:
        with pytest.raises(ValueError, match="oracle_conditions"):
            model.generate(
                initial,
                2,
                pads,
                oracle_conditions=batch["conditions"][:2, 1:2],
            )
