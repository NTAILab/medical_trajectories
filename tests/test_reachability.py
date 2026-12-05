from __future__ import annotations

import math

import pytest
import torch

from medical_transformer.quantization.reachability import (
    enumerate_decode_lattice,
    enumerate_joint_condition_ids,
    evaluate_discrete_state_coverage,
)
from medical_transformer.quantization.rvq import ResidualVectorQuantizer


def test_joint_condition_ids_cover_the_non_pad_grid() -> None:
    states = enumerate_joint_condition_ids([3, 2, 4])
    assert states.shape == (2 * 1 * 3, 3)
    assert len(torch.unique(states, dim=0)) == states.size(0)
    assert states.min() >= 0
    assert (
        states[:, 0].max() == 1 and states[:, 1].max() == 0 and states[:, 2].max() == 2
    )

    shifted = enumerate_joint_condition_ids([3, 2], feature_offsets=(0, 4))
    assert shifted.tolist()[0] == [0, 4]
    assert shifted[:, 1].min() == 4

    with pytest.raises(ValueError, match="cardinalities"):
        enumerate_joint_condition_ids([])
    with pytest.raises(ValueError, match="cardinalities"):
        enumerate_joint_condition_ids([1, 3])
    with pytest.raises(ValueError, match="max_states"):
        enumerate_joint_condition_ids([3, 3, 3], max_states=4)
    with pytest.raises(ValueError, match="feature_offsets"):
        enumerate_joint_condition_ids([3, 2], feature_offsets=(0,))


def test_decode_lattice_shape_and_limits() -> None:
    quantizer = ResidualVectorQuantizer(dim=4, codebook_size=2, num_codebooks=2)
    indices, decoded = enumerate_decode_lattice(
        quantizer, codebook_size=2, num_factors=2
    )
    assert indices.shape == (4, 2)
    assert decoded.shape == (4, 4)
    assert len(torch.unique(indices, dim=0)) == 4
    with pytest.raises(ValueError, match="max_combinations"):
        enumerate_decode_lattice(
            quantizer, codebook_size=4, num_factors=3, max_combinations=10
        )


def test_exact_codes_are_fully_covered_and_a_collapsed_book_is_not() -> None:
    quantizer = ResidualVectorQuantizer(
        dim=4, codebook_size=3, num_codebooks=1, use_ema=False
    )
    with torch.no_grad():
        quantizer.codebooks[0].copy_(torch.eye(3, 4))
    targets = quantizer.codebooks[0].detach().clone()
    report = evaluate_discrete_state_coverage(
        quantizer, targets, codebook_size=3, num_factors=1
    )
    assert report["n_states"] == 3
    assert report["n_combinations"] == 3
    assert report["n_unique_decoded"] == 3
    assert report["collision_fraction"] == pytest.approx(0.0)
    assert report["cosine_coverage"]["0.990"] == pytest.approx(1.0)
    assert report["nearest_l2_max"] == pytest.approx(0.0, abs=1e-5)
    assert report["capacity_bits"] == pytest.approx(math.log2(3))
    assert len(report["nearest_indices"]) == 3

    collapsed = ResidualVectorQuantizer(
        dim=4, codebook_size=2, num_codebooks=1, use_ema=False
    )
    with torch.no_grad():
        collapsed.codebooks.zero_()
        collapsed.codebooks[:, :, 0] = 1.0
    coverage = evaluate_discrete_state_coverage(
        collapsed,
        torch.eye(4),
        codebook_size=2,
        num_factors=1,
        cosine_thresholds=(0.99,),
    )
    assert coverage["n_unique_decoded"] == 1
    assert coverage["collision_fraction"] == pytest.approx(0.5)
    assert coverage["cosine_coverage"]["0.990"] == pytest.approx(0.25)


def test_coverage_rejects_bad_targets_and_thresholds() -> None:
    quantizer = ResidualVectorQuantizer(dim=2, codebook_size=2, num_codebooks=1)
    with pytest.raises(ValueError, match="n_states, dim"):
        evaluate_discrete_state_coverage(
            quantizer, torch.zeros(2), codebook_size=2, num_factors=1
        )
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_discrete_state_coverage(
            quantizer, torch.zeros(0, 2), codebook_size=2, num_factors=1
        )
    with pytest.raises(ValueError, match="threshold"):
        evaluate_discrete_state_coverage(
            quantizer,
            torch.zeros(1, 2),
            codebook_size=2,
            num_factors=1,
            cosine_thresholds=(1.5,),
        )
