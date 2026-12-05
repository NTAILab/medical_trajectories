from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from medical_transformer.cross_attention_backbone import (
    build_cabinet_to_condition_mask,
    build_condition_to_cabinet_mask,
)
from medical_transformer.metrics import Metrics
from medical_transformer.quantization import (
    ProductQuantizer,
    QuantizerConfig,
    enumerate_joint_condition_ids,
    save_quantizer,
)
from medical_transformer.train import (
    TrainConfig,
    build_model,
    make_data_bundle,
    prepare_data_split,
)


def _make_batch():
    config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(config)
    dataset = MedicalSequenceDataset.from_generator(
        generator,
        n_sequences=16,
        max_steps=6,
    )
    split = prepare_data_split(dataset, seed=0)
    bundle = make_data_bundle(split, batch_size=4)
    return split, next(iter(bundle.train_loader)), generator


@pytest.fixture(params=["interleaved", "dual_cross"])
def architecture(request):
    return request.param


def test_forward_output_shapes(architecture: str) -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(architecture=architecture, d_model=32, nhead=8, num_layers=2),
        split,
        torch.device("cpu"),
    )
    outputs = model(
        conditions=batch["conditions"],
        cabinets=batch["cabinets"],
        padding_mask=batch.get("padding_mask"),
        condition_mask=batch.get("condition_mask"),
        cabinet_mask=batch.get("cabinet_mask"),
    )

    batch_size = batch["cabinets"].size(0)
    tk = batch["cabinets"].size(1)
    assert outputs["cabinet_logits"].shape[:2] == (batch_size, tk)
    assert len(outputs["condition_logits"]) == batch["conditions"].size(-1)
    for logits in outputs["condition_logits"]:
        assert logits.shape[:2] == (batch_size, tk)


def test_compute_losses_runs(architecture: str) -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(architecture=architecture, d_model=32, nhead=8, num_layers=2),
        split,
        torch.device("cpu"),
    )
    losses = model.compute_losses(batch)
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["cabinet_loss"])
    assert torch.isfinite(losses["condition_loss"])


def test_generate_output_shapes(architecture: str) -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(architecture=architecture, d_model=32, nhead=8, num_layers=2),
        split,
        torch.device("cpu"),
    )
    max_steps = 4
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=max_steps,
        condition_pad_ids=split.condition_pad_ids,
    )
    assert generated["conditions"].shape == (
        batch["conditions"].size(0),
        max_steps + 1,
        batch["conditions"].size(-1),
    )
    assert generated["cabinets"].shape == (batch["conditions"].size(0), max_steps)


def test_dual_cross_attention_masks() -> None:
    tk, tc = 4, 5
    cab_to_cond = build_cabinet_to_condition_mask(tk, tc, torch.device("cpu"))
    cond_to_cab = build_condition_to_cabinet_mask(tc, tk, torch.device("cpu"))

    assert cab_to_cond[0, 0].item() is False
    assert cab_to_cond[0, 1].item() is True
    assert cab_to_cond[3, 3].item() is False
    assert cab_to_cond[3, 4].item() is True

    assert cond_to_cab[0, 0].item() is True
    assert cond_to_cab[1, 0].item() is False
    assert cond_to_cab[4, 3].item() is False


def test_dual_cross_backbone_output_heads() -> None:
    from medical_transformer.cross_attention_backbone import (
        DualStreamCrossAttentionBackbone,
    )

    d_model = 16
    backbone = DualStreamCrossAttentionBackbone(
        d_model=d_model,
        nhead=4,
        num_layers=1,
        ff_dim=32,
        max_conditions_len=8,
        max_cabinets_len=8,
    )
    cond = torch.randn(2, 4, d_model)
    cab = torch.randn(2, 3, d_model)

    out = backbone(cond, cab)
    assert out.cabinet_hidden.shape == (2, 3, d_model)
    assert out.next_condition_hidden.shape == (2, 3, d_model)
    assert out.condition_context.shape == (2, 4, d_model)
    # Prediction heads use different streams (not the old leaky mapping).
    assert not torch.allclose(out.cabinet_hidden, out.next_condition_hidden)


def test_dual_cross_untrained_accuracy_not_saturated() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(architecture="dual_cross", d_model=32, nhead=8, num_layers=2),
        split,
        torch.device("cpu"),
    )
    model.eval()
    with torch.no_grad():
        outputs = model(
            conditions=batch["conditions"],
            cabinets=batch["cabinets"],
            condition_mask=batch["condition_mask"],
            cabinet_mask=batch["cabinet_mask"],
        )
    preds = outputs["cabinet_logits"].argmax(dim=-1)
    local_targets = batch["cabinets"] - split.token_layout.cabinet_offset
    mask = batch["cabinet_mask"]
    acc = (preds[mask] == local_targets[mask]).float().mean().item()
    assert acc < 0.9


def test_interleaved_backbone_alignment() -> None:
    from medical_transformer.trajectory_backbone import (
        InterleavedBackbone,
        interleave_tokens,
    )

    d_model = 16
    encoder_layer = torch.nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=4,
        dim_feedforward=32,
        batch_first=True,
    )
    transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=1)
    backbone = InterleavedBackbone(
        transformer,
        d_model=d_model,
        max_seq_len=20,
    )

    backbone.eval()
    cond = torch.randn(1, 4, d_model)
    cab = torch.randn(1, 3, d_model)
    with torch.no_grad():
        interleaved = backbone.position(interleave_tokens(cond, cab))
        seq_len = interleaved.size(1)
        causal_mask = InterleavedBackbone.build_causal_mask(seq_len, interleaved.device)
        hidden = backbone.transformer(interleaved, mask=causal_mask)
        output = backbone(cond, cab)
    torch.testing.assert_close(output.cabinet_hidden, hidden[:, 0:-1:2, :])
    torch.testing.assert_close(output.next_condition_hidden, hidden[:, 1::2, :])
    torch.testing.assert_close(output.condition_context, hidden[:, 0::2, :])


def test_dual_cross_rvq_forward_loss_and_generate() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_rvq",
            d_model=32,
            nhead=8,
            num_layers=2,
            rvq_codebook_size=16,
            rvq_num_codebooks=2,
        ),
        split,
        torch.device("cpu"),
    )
    assert model.uses_codebook_conditions
    losses = model.compute_losses(batch)
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["index_loss"])
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=3,
        condition_pad_ids=split.condition_pad_ids,
    )
    assert generated["conditions"].shape[1] == 4
    assert generated["cabinets"].shape[1] == 3
    assert "condition_embeddings" in generated
    assert generated["condition_embeddings"].shape == (
        batch["conditions"].size(0),
        4,
        32,
    )


def test_dual_cross_regression_forward_loss_and_generate() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_regression",
            d_model=32,
            nhead=8,
            num_layers=2,
        ),
        split,
        torch.device("cpu"),
    )
    assert model.regression_head is not None
    assert not model.uses_codebook_conditions
    assert model.uses_injected_condition_vectors
    losses = model.compute_losses(batch)
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["regression_loss"])
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=3,
        condition_pad_ids=split.condition_pad_ids,
    )
    assert generated["conditions"].shape[1] == 4
    assert "condition_embeddings" in generated
    reencoded = model.token_encoders.encode_conditions(generated["conditions"])
    torch.testing.assert_close(
        generated["condition_embeddings"][:, :1],
        reencoded[:, :1],
        atol=1e-5,
        rtol=1e-5,
    )
    assert not torch.allclose(
        generated["condition_embeddings"][:, 1:],
        reencoded[:, 1:],
        atol=1e-5,
        rtol=1e-5,
    )


def test_dual_cross_regression_metrics_include_embedding_recovery() -> None:
    from medical_transformer.train import create_training_state

    split, batch, _ = _make_batch()
    config = TrainConfig(architecture="dual_cross_regression", d_model=32, nhead=8)
    model = build_model(config, split, torch.device("cpu"))
    state = create_training_state(
        model, config, split, torch.device("cpu"), track_rollout=False
    )
    losses = model.compute_losses(batch)
    state.val_metrics.update_batch(batch, losses)
    computed = state.val_metrics.compute()
    assert "embedding_cosine" in computed
    assert "index_acc" not in computed


def test_dual_cross_pq_forward_loss_and_generate_injects() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=8,
            pq_num_subspaces=4,
        ),
        split,
        torch.device("cpu"),
    )
    assert model.uses_codebook_conditions
    losses = model.compute_losses(batch)
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["index_loss"])
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=3,
        condition_pad_ids=split.condition_pad_ids,
    )
    reencoded = model.token_encoders.encode_conditions(generated["conditions"])
    torch.testing.assert_close(
        generated["condition_embeddings"][:, :1],
        reencoded[:, :1],
        atol=1e-5,
        rtol=1e-5,
    )
    assert not torch.allclose(
        generated["condition_embeddings"][:, 1:],
        reencoded[:, 1:],
        atol=1e-5,
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="padding_mask is not supported"):
        model.generate(
            initial_conditions=batch["conditions"][:, 0, :],
            max_steps=3,
            condition_pad_ids=split.condition_pad_ids,
            padding_mask=batch["padding_mask"],
        )
    oracle_generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=3,
        condition_pad_ids=split.condition_pad_ids,
        oracle_conditions=batch["conditions"][:, 1:4, :],
    )
    assert oracle_generated["condition_embeddings"].shape == (
        batch["conditions"].size(0),
        4,
        32,
    )


def test_dual_cross_fsq_forward_loss_and_generate() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_fsq",
            d_model=32,
            nhead=8,
            num_layers=1,
            fsq_latent_dim=4,
            fsq_levels=5,
        ),
        split,
        torch.device("cpu"),
    )
    assert model.uses_codebook_conditions
    losses = model.compute_losses(batch)
    assert torch.isfinite(losses["loss"])
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=3,
        condition_pad_ids=split.condition_pad_ids,
    )
    assert generated["condition_embeddings"].shape[-1] == 32
    reencoded = model.token_encoders.encode_conditions(generated["conditions"])
    assert not torch.allclose(
        generated["condition_embeddings"][:, 1:],
        reencoded[:, 1:],
        atol=1e-5,
        rtol=1e-5,
    )


def test_dual_cross_rvq_generate_injects_vector_not_reencoded_ids() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_rvq",
            d_model=32,
            nhead=8,
            num_layers=1,
            rvq_codebook_size=16,
            rvq_num_codebooks=2,
        ),
        split,
        torch.device("cpu"),
    )
    generated = model.generate(
        initial_conditions=batch["conditions"][:, 0, :],
        max_steps=3,
        condition_pad_ids=split.condition_pad_ids,
    )
    reencoded = model.token_encoders.encode_conditions(generated["conditions"])
    torch.testing.assert_close(
        generated["condition_embeddings"][:, :1],
        reencoded[:, :1],
        atol=1e-5,
        rtol=1e-5,
    )
    assert not torch.allclose(
        generated["condition_embeddings"][:, 1:],
        reencoded[:, 1:],
        atol=1e-5,
        rtol=1e-5,
    )


def test_dual_cross_rvq_index_loss_ignores_padded_steps() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_rvq",
            d_model=32,
            nhead=4,
            num_layers=1,
            rvq_codebook_size=8,
            rvq_num_codebooks=2,
        ),
        split,
        torch.device("cpu"),
    )
    batch = dict(batch)
    batch["condition_mask"] = torch.zeros_like(batch["condition_mask"])
    batch["condition_mask"][:, 0] = True
    losses = model.compute_losses(batch)
    assert torch.isfinite(losses["index_loss"])
    assert float(losses["index_loss"]) == 0.0


def test_dual_cross_rvq_metrics_include_index_recovery() -> None:
    from medical_transformer.train import create_training_state

    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_rvq",
            d_model=32,
            nhead=8,
            num_layers=1,
            rvq_codebook_size=8,
            rvq_num_codebooks=2,
        ),
        split,
        torch.device("cpu"),
    )
    state = create_training_state(
        model,
        TrainConfig(
            architecture="dual_cross_rvq", rvq_codebook_size=8, rvq_num_codebooks=2
        ),
        split,
        torch.device("cpu"),
        track_rollout=False,
    )
    losses = model.compute_losses(batch)
    state.val_metrics.update_batch(batch, losses)
    flat = state.val_metrics.flatten(prefix="val_")
    assert "val_index_acc" in flat
    assert "val_free_index_acc" in flat
    assert "val_embedding_cosine" in flat
    assert "val_free_embedding_cosine" in flat
    assert "val_gap_quant" in flat
    assert "val_gap_model_free" in flat
    assert "val_oracle_readout_condition_acc" in flat
    assert "val_index_acc_book_0" in flat
    assert "val_index_acc_book_1" in flat
    assert "val_free_index_acc_book_0" in flat
    assert "val_free_index_acc_book_1" in flat


def test_free_index_acc_resets_between_epochs() -> None:
    metrics = Metrics(
        num_cabinets=4,
        feature_cardinalities=[3],
        condition_feature_offsets=[0],
        track_codebook=True,
        codebook_size=4,
        num_codebooks=1,
    )
    cabinet_logits = torch.zeros(2, 3, 4)
    cabinet_targets = torch.ones(2, 3, dtype=torch.long)
    cabinet_mask = torch.ones(2, 3, dtype=torch.bool)
    condition_logits = [torch.zeros(2, 3, 3)]
    condition_targets = torch.zeros(2, 3, 1, dtype=torch.long)
    condition_mask = torch.ones(2, 3, dtype=torch.bool)
    teacher_indices = torch.zeros(2, 3, 1, dtype=torch.long)

    def _update(correct: bool) -> None:
        logits = torch.zeros(2, 3, 4)
        logits[..., 0 if correct else 1] = 10.0
        metrics.update(
            cabinet_logits=cabinet_logits,
            cabinet_targets=cabinet_targets,
            cabinet_mask=cabinet_mask,
            condition_logits=condition_logits,
            condition_targets=condition_targets,
            condition_mask=condition_mask,
            loss=0.2,
            cabinet_loss=0.1,
            condition_loss=0.1,
            index_loss=0.1,
            index_logits=[logits],
            teacher_indices=teacher_indices,
            free_index_logits=[logits],
            embedding_mse=0.05,
            embedding_cosine=0.9,
            free_embedding_cosine=0.4,
            oracle_embedding_cosine=0.95,
            oracle_readout_condition_acc=0.5,
        )

    _update(correct=True)
    assert metrics.compute()["free_index_acc"] == pytest.approx(1.0)
    metrics.reset()
    _update(correct=False)
    assert metrics.compute()["free_index_acc"] == pytest.approx(0.0)


def test_vector_rollout_metrics_include_embedding_cosine() -> None:
    from medical_transformer.train import create_training_state, evaluate

    split, _, _ = _make_batch()
    config = TrainConfig(
        architecture="dual_cross_pq",
        d_model=32,
        nhead=8,
        num_layers=1,
        pq_codebook_size=8,
        pq_num_subspaces=4,
        batch_size=4,
    )
    model = build_model(config, split, torch.device("cpu"))
    bundle = make_data_bundle(split, batch_size=4)
    state = create_training_state(
        model,
        config,
        split,
        torch.device("cpu"),
        track_rollout=True,
    )
    evaluate(
        model,
        bundle.val_loader,
        torch.device("cpu"),
        state.val_metrics,
        condition_pad_ids=bundle.condition_pad_ids,
    )
    flat = state.val_metrics.flatten(prefix="val_")
    assert "val_rollout_embedding_cosine" in flat
    assert "val_cabinet_oracle_index_rollout_acc" in flat
    assert "val_oracle_index_rollout_embedding_cosine" in flat
    assert "val_index_acc" in flat
    assert "val_free_index_acc" in flat
    assert torch.isfinite(torch.tensor(flat["val_rollout_embedding_cosine"]))
    assert 0.0 <= flat["val_index_acc"] <= 1.0
    assert 0.0 <= flat["val_free_index_acc"] <= 1.0
    assert 0.0 <= flat["val_cabinet_oracle_index_rollout_acc"] <= 1.0


def test_pq_checkpoint_shape_mismatch_fails_before_head_build(tmp_path) -> None:
    split, _, _ = _make_batch()
    checkpoint_config = QuantizerConfig(
        kind="pq",
        dim=32,
        codebook_size=4,
        num_factors=4,
    )
    quantizer = ProductQuantizer.from_config(checkpoint_config)
    checkpoint = tmp_path / "pq.pt"
    save_quantizer(checkpoint, quantizer, checkpoint_config)

    with pytest.raises(ValueError, match="codebook_size"):
        build_model(
            TrainConfig(
                architecture="dual_cross_pq",
                d_model=32,
                nhead=8,
                num_layers=1,
                pq_codebook_size=8,
                pq_num_subspaces=4,
                quantizer_ckpt=str(checkpoint),
            ),
            split,
            torch.device("cpu"),
        )


def test_pq_checkpoint_rotation_mismatch_fails_before_head_build(tmp_path) -> None:
    split, _, _ = _make_batch()
    checkpoint_config = QuantizerConfig(
        kind="pq",
        dim=32,
        codebook_size=4,
        num_factors=4,
        use_rotation=True,
    )
    quantizer = ProductQuantizer.from_config(checkpoint_config)
    checkpoint = tmp_path / "pq_rotation.pt"
    save_quantizer(checkpoint, quantizer, checkpoint_config)

    with pytest.raises(ValueError, match="use_rotation"):
        build_model(
            TrainConfig(
                architecture="dual_cross_pq",
                d_model=32,
                nhead=8,
                num_layers=1,
                pq_codebook_size=4,
                pq_num_subspaces=4,
                pq_use_rotation=False,
                quantizer_ckpt=str(checkpoint),
            ),
            split,
            torch.device("cpu"),
        )


def test_codebook_condition_space_diagnostic_covers_all_joint_states() -> None:
    from medical_transformer.train import evaluate_codebook_condition_space

    split, _, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=2,
            pq_num_subspaces=2,
        ),
        split,
        torch.device("cpu"),
    )
    model.train()
    report = evaluate_codebook_condition_space(
        model,
        split,
        torch.device("cpu"),
        max_combinations=4,
    )
    assert report["n_states"] == 24
    assert report["n_combinations"] == 4
    assert 0.0 <= report["oracle_readout_condition_acc"] <= 1.0
    assert model.training
    with pytest.raises(ValueError, match="max_states"):
        evaluate_codebook_condition_space(
            model,
            split,
            torch.device("cpu"),
            max_states=10,
        )

    model.eval()
    evaluate_codebook_condition_space(model, split, torch.device("cpu"))
    assert not model.training


def _bias_condition_decoder(decoder: nn.Module, class_index: int) -> None:
    with torch.no_grad():
        for module in decoder.modules():
            if isinstance(module, nn.Linear):
                module.weight.zero_()
                if module.bias is not None:
                    module.bias.zero_()
        for head in decoder.heads:
            head.bias[class_index] = 10.0


def test_vector_readout_scores_assembled_vectors_not_hidden_states() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=8,
            pq_num_subspaces=4,
        ),
        split,
        torch.device("cpu"),
    )
    discrete = build_model(
        TrainConfig(architecture="dual_cross", d_model=32, nhead=8, num_layers=1),
        split,
        torch.device("cpu"),
    )
    regression = build_model(
        TrainConfig(
            architecture="dual_cross_regression", d_model=32, nhead=8, num_layers=1
        ),
        split,
        torch.device("cpu"),
    )
    assert discrete.vector_readout is None
    assert model.vector_readout is not None
    assert model.vector_readout is not model.output_heads.condition_decoder
    assert regression.vector_readout is not None
    assert regression.vector_readout is not regression.output_heads.condition_decoder

    losses = model.compute_losses(batch)
    losses["loss"].backward()
    readout_grad = model.vector_readout.heads[0].weight.grad
    assert readout_grad is not None
    assert float(readout_grad.abs().sum()) > 0
    for param in model.token_encoders.condition_encoder.parameters():
        assert param.requires_grad is False
        assert param.grad is None
    assert model.quantizer is not None
    for param in model.quantizer.parameters():
        assert param.requires_grad is False

    _bias_condition_decoder(model.output_heads.condition_decoder, 0)
    _bias_condition_decoder(model.vector_readout, 1)
    vectors = torch.randn(4, 32)
    local_ids = model._readout_condition_ids(vectors)
    local = model.token_encoders.global_to_local_conditions(local_ids)
    assert torch.all(local == 1)

    targets = torch.ones(4, batch["conditions"].size(-1), dtype=torch.long)
    targets = model.token_encoders.local_to_global_conditions(targets)
    accuracy = model.condition_accuracy_from_vectors(
        vectors, targets, torch.ones(4, dtype=torch.bool)
    )
    assert float(accuracy) == pytest.approx(1.0)
    hidden_preds = torch.stack(
        [
            logits.argmax(dim=-1)
            for logits in model.output_heads.condition_decoder(vectors)
        ],
        dim=-1,
    )
    assert torch.all(hidden_preds == 0)


def test_vector_readout_learns_joint_condition_states() -> None:
    torch.manual_seed(0)
    split, _, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=8,
            pq_num_subspaces=4,
        ),
        split,
        torch.device("cpu"),
    )
    states = enumerate_joint_condition_ids(
        split.feature_cardinalities,
        feature_offsets=list(split.token_layout.feature_offsets),
    )
    assert states.size(0) == 24
    model.eval()
    with torch.no_grad():
        vectors = model.token_encoders.encode_conditions(states)
    mask = torch.ones(states.size(0), 1, dtype=torch.bool)
    optimizer = torch.optim.Adam(model.vector_readout.parameters(), lr=5e-2)
    model.vector_readout.train()
    for _ in range(300):
        optimizer.zero_grad()
        loss = model._vector_readout_loss(
            vectors.unsqueeze(1), states.unsqueeze(1), mask
        )
        loss.backward()
        optimizer.step()

    model.vector_readout.eval()
    accuracy = model.condition_accuracy_from_vectors(
        vectors, states, torch.ones(states.size(0), dtype=torch.bool)
    )
    assert float(accuracy) > 0.85


def test_parallel_teacher_and_free_logits_match() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=8,
            pq_num_subspaces=4,
            index_prediction="parallel",
        ),
        split,
        torch.device("cpu"),
    )
    assert TrainConfig().index_prediction == "parallel"
    model.train()
    losses = model.compute_losses(batch)
    paired_logits = zip(
        losses["index_logits"], losses["free_index_logits"], strict=True
    )
    for teacher, free in paired_logits:
        torch.testing.assert_close(teacher, free)


def test_ar_depth_losses_expose_distinct_teacher_and_free_logits() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=8,
            pq_num_subspaces=4,
            index_prediction="ar_depth",
        ),
        split,
        torch.device("cpu"),
    )
    assert model.index_heads is not None and model.quantizer is not None
    model.eval()
    losses = model.compute_losses(batch)
    teacher = losses["index_logits"]
    free = losses["free_index_logits"]
    torch.testing.assert_close(teacher[0], free[0])
    outputs = model(
        batch["conditions"],
        batch["cabinets"],
        condition_mask=batch["condition_mask"],
        cabinet_mask=batch["cabinet_mask"],
    )
    replayed_free = model.index_heads(
        outputs["next_condition_hidden"],
        codebooks=model.quantizer.codebooks,
    )
    for book_logits, replayed in zip(free, replayed_free):
        torch.testing.assert_close(book_logits, replayed)

    teacher_indices = losses["teacher_indices"].clone()
    if torch.equal(replayed_free[0].argmax(dim=-1), teacher_indices[..., 0]):
        teacher_indices[..., 0] = (
            teacher_indices[..., 0] + 1
        ) % model.index_heads.codebook_size
    forced_teacher = model.index_heads(
        outputs["next_condition_hidden"],
        teacher_indices=teacher_indices,
        codebooks=model.quantizer.codebooks,
    )
    torch.testing.assert_close(forced_teacher[0], replayed_free[0])
    assert not torch.equal(forced_teacher[1], replayed_free[1])

    model.train()
    train_losses = model.compute_losses(batch)
    torch.testing.assert_close(
        train_losses["index_logits"][0],
        train_losses["free_index_logits"][0],
    )


def test_condition_accuracy_from_vectors_empty_mask_is_zero() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=8,
            pq_num_subspaces=4,
        ),
        split,
        torch.device("cpu"),
    )
    vectors = torch.randn(2, 32)
    targets = batch["conditions"][:2, 0]
    mask = torch.zeros(2, dtype=torch.bool)
    acc = model.condition_accuracy_from_vectors(vectors, targets, mask)
    assert float(acc) == 0.0


def test_generate_rejects_nonpositive_horizon_and_codebook_padding_mask() -> None:
    split, batch, _ = _make_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_pq",
            d_model=32,
            nhead=8,
            num_layers=1,
            pq_codebook_size=8,
            pq_num_subspaces=4,
        ),
        split,
        torch.device("cpu"),
    )
    initial = batch["conditions"][:, 0]
    pad_ids = split.condition_pad_ids
    with pytest.raises(ValueError, match="max_steps"):
        model.generate(initial, max_steps=0, condition_pad_ids=pad_ids)
    with pytest.raises(ValueError, match="padding_mask"):
        model.generate(
            initial,
            max_steps=2,
            condition_pad_ids=pad_ids,
            padding_mask=torch.ones(initial.size(0), 4, dtype=torch.bool),
        )
