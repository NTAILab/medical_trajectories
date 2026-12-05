from __future__ import annotations

import pytest
import torch

from decoders.cabinet_decoder import CabinetDecoder
from decoders.condition_decoder import ConditionDecoder
from decoders.condition_regression import ConditionRegressionHead
from decoders.medical_output_decoder import MedicalOutputHeads
from encoders.cabinet_encoder import CabinetSimpleEncoder
from encoders.condition_encoder import ConditionEncoder
from encoders.medical_sequence_encoder import MedicalTokenEncoders
from medical_transformer.cross_attention_backbone import (
    DualStreamCrossAttentionBackbone,
    build_cabinet_to_condition_mask,
    build_causal_self_mask,
    build_condition_to_cabinet_mask,
)
from medical_transformer.trajectory_backbone import (
    InterleavedBackbone,
    LearnedPositionalEncoding,
    interleave_tokens,
)
from structures.cabinets import Cabinet, PaddingCabinet
from structures.patient_statuses import ConditionSpec, PatientConditionSchema
from medical_transformer.train import TrainConfig
from structures.token_layout import TokenIdLayout


@pytest.fixture
def layout() -> TokenIdLayout:
    schema = PatientConditionSchema(
        [ConditionSpec(3), ConditionSpec(2), ConditionSpec(4)]
    )
    return TokenIdLayout(schema=schema, num_cabinets=6)


# Token layout


def test_layout_ranges_are_contiguous_and_disjoint(layout: TokenIdLayout) -> None:
    assert layout.feature_offsets == (0, 4, 7)
    assert layout.condition_vocab_size == 12
    assert layout.cabinet_offset == 12
    assert layout.cabinet_vocab_size == 7
    assert layout.total_vocab_size == 19
    assert layout.condition_token_ids.isdisjoint(layout.cabinet_token_ids)
    assert layout.condition_token_ids | layout.cabinet_token_ids == set(range(19))


def test_layout_condition_roundtrip_including_pad(layout: TokenIdLayout) -> None:
    pad = layout.schema.PAD
    seen = set()
    for i, n_states in enumerate((3, 2, 4)):
        for state in [*range(n_states), pad]:
            token = layout.encode_condition_feature(i, state)
            assert layout.decode_condition_feature(i, token) == state
            assert token not in seen
            seen.add(token)
        assert layout.condition_pad_global_id(i) == layout.feature_offsets[i] + n_states
    assert seen == set(layout.condition_token_ids)


def test_layout_cabinet_roundtrip(layout: TokenIdLayout) -> None:
    assert (
        layout.encode_cabinet(PaddingCabinet()) == layout.cabinet_pad_global_id() == 12
    )
    for index in range(6):
        token = layout.encode_cabinet(Cabinet(time=0, cabinet_index=index))
        assert layout.decode_cabinet(token) == index + 1
        assert layout.cabinet_local_id(token) == Cabinet(0, index).token_id


def test_layout_rejects_foreign_tokens(layout: TokenIdLayout) -> None:
    with pytest.raises(ValueError):
        layout.decode_condition_feature(0, layout.feature_offsets[1])
    with pytest.raises(ValueError):
        layout.decode_cabinet(layout.condition_vocab_size - 1)
    with pytest.raises(ValueError):
        layout.encode_condition_feature(1, 2)
    with pytest.raises(ValueError):
        TokenIdLayout(schema=layout.schema, num_cabinets=0)


# Encoders


def test_token_encoders_convert_global_and_local_ids(layout: TokenIdLayout) -> None:
    encoders = MedicalTokenEncoders(
        feature_cardinalities=[4, 3, 5],
        num_cabinets=layout.cabinet_vocab_size,
        d_model=16,
        token_layout=layout,
    )
    local = torch.tensor([[[0, 1, 3], [2, 2, 4]]])
    global_ids = encoders.local_to_global_conditions(local)
    assert global_ids.tolist() == [[[0, 5, 10], [2, 6, 11]]]
    assert torch.equal(encoders.global_to_local_conditions(global_ids), local)
    cabinets = torch.tensor([[13, 18]])
    assert encoders.global_to_local_cabinets(cabinets).tolist() == [[1, 6]]
    assert encoders.encode_conditions(global_ids).shape == (1, 2, 16)
    assert encoders.encode_cabinets(cabinets).shape == (1, 2, 16)


def test_condition_encoder_2d_matches_3d_and_uses_every_feature() -> None:
    torch.manual_seed(0)
    encoder = ConditionEncoder([4, 3, 5], feature_embedding_dim=4, d_model=8).eval()
    x = torch.tensor([[1, 2, 3], [0, 0, 4]])
    torch.testing.assert_close(encoder(x), encoder(x.unsqueeze(1)).squeeze(1))
    for i in range(3):
        changed = x.clone()
        changed[:, i] = (changed[:, i] + 1) % torch.tensor([4, 3, 5])[i]
        assert not torch.allclose(encoder(changed), encoder(x))
    with pytest.raises(ValueError, match="condition features"):
        encoder(torch.zeros(2, 2, dtype=torch.long))
    with pytest.raises(ValueError):
        encoder(torch.zeros(2, dtype=torch.long))


def test_cabinet_encoder_pad_is_zero_and_gets_no_gradient() -> None:
    encoder = CabinetSimpleEncoder(num_cabinets=7, d_model=8)
    x = torch.tensor([[0, 3, 0, 6]])
    out = encoder(x)
    assert torch.count_nonzero(out[0, 0]) == 0 and torch.count_nonzero(out[0, 2]) == 0
    out.sum().backward()
    assert torch.count_nonzero(encoder.embedding.weight.grad[0]) == 0
    assert torch.count_nonzero(encoder.embedding.weight.grad[3]) > 0
    torch.testing.assert_close(
        encoder(torch.tensor([3])), encoder(torch.tensor([[3]]))[:, 0]
    )
    with pytest.raises(ValueError):
        encoder(torch.zeros(1, 1, 1, dtype=torch.long))


# Decoders


def test_decoders_shapes_and_2d_3d_agreement() -> None:
    torch.manual_seed(0)
    cabinet = CabinetDecoder(d_model=8, num_cabinets=7).eval()
    condition = ConditionDecoder(d_model=8, feature_cardinalities=[4, 3, 5]).eval()
    hidden = torch.randn(2, 5, 8)
    assert cabinet(hidden).shape == (2, 5, 7)
    torch.testing.assert_close(cabinet(hidden[:, 0]), cabinet(hidden)[:, 0])
    logits = condition(hidden)
    assert [tuple(l.shape) for l in logits] == [(2, 5, 4), (2, 5, 3), (2, 5, 5)]
    for flat, full in zip(condition(hidden[:, 0]), logits):
        torch.testing.assert_close(flat, full[:, 0])
    with pytest.raises(ValueError):
        CabinetDecoder(d_model=8, num_cabinets=0)
    with pytest.raises(ValueError, match="CabinetDecoder"):
        cabinet(torch.randn(8))
    with pytest.raises(ValueError):
        condition(torch.randn(8))


def test_output_heads_delegate_to_both_decoders() -> None:
    heads = MedicalOutputHeads(d_model=8, feature_cardinalities=[4, 3], num_cabinets=5)
    hidden = torch.randn(2, 3, 8)
    assert heads.cabinet_decoder(hidden).shape == (2, 3, 5)
    logits = heads.condition_decoder(hidden)
    assert [tuple(item.shape) for item in logits] == [(2, 3, 4), (2, 3, 3)]
    with pytest.raises(ValueError, match="d_model"):
        ConditionRegressionHead(0)


# Backbone pieces


def test_interleave_order_and_validation() -> None:
    cond = torch.arange(3).float().view(1, 3, 1)
    cab = (10 + torch.arange(2)).float().view(1, 2, 1)
    assert interleave_tokens(cond, cab).flatten().tolist() == [0, 10, 1, 11, 2]
    with pytest.raises(ValueError, match="Tc == Tk \\+ 1"):
        interleave_tokens(cond, cond)
    with pytest.raises(ValueError, match="dims differ"):
        interleave_tokens(cond, torch.zeros(1, 2, 2))


def test_positional_encoding_adds_one_vector_per_position() -> None:
    position = LearnedPositionalEncoding(max_len=6, d_model=4)
    x = torch.zeros(2, 5, 4)
    out = position(x)
    torch.testing.assert_close(out[0], position.embedding.weight[:5])
    torch.testing.assert_close(out[0], out[1])
    with pytest.raises(IndexError):
        position(torch.zeros(1, 7, 4))


def test_attention_masks_encode_the_c_a_order() -> None:
    """Order c0 a0 c1 a1 ...: a_i sees c_0..c_i; c_i sees a_0..a_{i-1}."""
    tc, tk = 5, 4
    device = torch.device("cpu")
    self_mask = build_causal_self_mask(tc, device)
    cab_to_cond = build_cabinet_to_condition_mask(tk, tc, device)
    cond_to_cab = build_condition_to_cabinet_mask(tc, tk, device)
    for i in range(tc):
        for j in range(tc):
            assert bool(self_mask[i, j]) == (j > i)
    for i in range(tk):
        for j in range(tc):
            assert bool(cab_to_cond[i, j]) == (j > i)
    for i in range(tc):
        for j in range(tk):
            assert bool(cond_to_cab[i, j]) == (j >= i)
    assert torch.equal(
        InterleavedBackbone.build_causal_mask(7, device),
        build_causal_self_mask(7, device),
    )


def test_train_config_rejects_inconsistent_sizes() -> None:
    TrainConfig().validate()
    with pytest.raises(ValueError, match="divisible by nhead"):
        TrainConfig(d_model=30, nhead=8).validate()
    with pytest.raises(ValueError, match="rvq_codebook_size"):
        TrainConfig(architecture="dual_cross_rvq", rvq_codebook_size=1).validate()
    with pytest.raises(ValueError, match="rvq_num_codebooks"):
        TrainConfig(architecture="dual_cross_rvq", rvq_num_codebooks=0).validate()
    with pytest.raises(ValueError, match="pq_codebook_size"):
        TrainConfig(architecture="dual_cross_pq", pq_codebook_size=1).validate()
    with pytest.raises(ValueError, match="pq_num_subspaces"):
        TrainConfig(architecture="dual_cross_pq", pq_num_subspaces=0).validate()
    with pytest.raises(ValueError, match="must divide"):
        TrainConfig(
            architecture="dual_cross_pq", d_model=32, pq_num_subspaces=3
        ).validate()
    with pytest.raises(ValueError, match="fsq_latent_dim"):
        TrainConfig(architecture="dual_cross_fsq", fsq_latent_dim=0).validate()
    with pytest.raises(ValueError, match="fsq_levels"):
        TrainConfig(architecture="dual_cross_fsq", fsq_levels=1).validate()
    with pytest.raises(ValueError, match="phase_a_epochs"):
        TrainConfig(phase_a_epochs=-1).validate()


def test_dual_stream_handles_sequence_without_cabinets() -> None:
    backbone = DualStreamCrossAttentionBackbone(
        d_model=8,
        nhead=2,
        num_layers=1,
        ff_dim=16,
        max_conditions_len=4,
        max_cabinets_len=3,
    )
    out = backbone(torch.randn(2, 1, 8), torch.randn(2, 0, 8))
    assert out.cabinet_hidden.shape == (2, 0, 8)
    assert out.next_condition_hidden.shape == (2, 0, 8)
    assert out.condition_context.shape == (2, 1, 8)
    with pytest.raises(ValueError, match="Tc == Tk \\+ 1"):
        backbone(torch.randn(2, 2, 8), torch.randn(2, 2, 8))
