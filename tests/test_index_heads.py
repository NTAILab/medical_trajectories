from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from decoders.index_decoder import IndexPredictionHeads, depth_loss_weights


def test_depth_weights_mean_one_and_decreasing() -> None:
    weights = depth_loss_weights(4)
    assert weights.mean().item() == pytest.approx(1.0)
    assert torch.all(weights[:-1] >= weights[1:])


def test_parallel_logits_shapes() -> None:
    heads = IndexPredictionHeads(
        d_model=16, codebook_size=8, num_codebooks=3, mode="parallel"
    )
    hidden = torch.randn(2, 5, 16)
    logits = heads(hidden)
    assert len(logits) == 3
    for item in logits:
        assert item.shape == (2, 5, 8)


def test_ar_depth_teacher_forcing_shapes_and_loss() -> None:
    heads = IndexPredictionHeads(
        d_model=16, codebook_size=8, num_codebooks=3, mode="ar_depth"
    )
    hidden = torch.randn(2, 5, 16)
    codebooks = torch.randn(3, 8, 16)
    teacher = torch.randint(0, 8, (2, 5, 3))
    logits = heads(hidden, teacher_indices=teacher, codebooks=codebooks)
    assert len(logits) == 3
    loss = heads.compute_loss(logits, teacher)
    assert torch.isfinite(loss)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[:, -1] = False
    masked = heads.compute_loss(logits, teacher, mask=mask)
    assert torch.isfinite(masked)


def test_ar_depth_requires_codebooks() -> None:
    heads = IndexPredictionHeads(
        d_model=8, codebook_size=4, num_codebooks=2, mode="ar_depth"
    )
    with pytest.raises(ValueError, match="codebooks"):
        heads(torch.randn(2, 8))


def test_ar_depth_teacher_forcing_changes_later_books() -> None:
    torch.manual_seed(0)
    heads = IndexPredictionHeads(
        d_model=8, codebook_size=4, num_codebooks=3, mode="ar_depth"
    )
    hidden = torch.randn(2, 5, 8)
    codebooks = torch.randn(3, 4, 8)
    free_logits = heads(hidden, codebooks=codebooks)
    free_book0 = free_logits[0].argmax(dim=-1)
    teacher = torch.zeros(2, 5, 3, dtype=torch.long)
    if torch.equal(free_book0, teacher[..., 0]):
        teacher = torch.ones_like(teacher)
    teacher_logits = heads(hidden, teacher_indices=teacher, codebooks=codebooks)
    torch.testing.assert_close(teacher_logits[0], free_logits[0])
    assert not torch.equal(teacher_logits[1], free_logits[1])


def test_parallel_loss_weights_books_equally() -> None:
    parallel = IndexPredictionHeads(
        d_model=8, codebook_size=4, num_codebooks=2, mode="parallel"
    )
    autoregressive = IndexPredictionHeads(
        d_model=8, codebook_size=4, num_codebooks=2, mode="ar_depth"
    )
    book0 = torch.full((2, 3, 4), -5.0)
    book0[..., 0] = 5.0
    book1 = torch.zeros(2, 3, 4)
    logits = [book0, book1]
    targets = torch.zeros(2, 3, 2, dtype=torch.long)
    targets[..., 1] = 1

    per_book = [
        F.cross_entropy(
            book_logits.reshape(-1, 4),
            targets[..., book_idx].reshape(-1),
        )
        for book_idx, book_logits in enumerate(logits)
    ]
    uniform = parallel.compute_loss(logits, targets)
    assert float(uniform) == pytest.approx(float(torch.stack(per_book).sum()))
    assert not torch.allclose(per_book[0], per_book[1])
    assert float(autoregressive.compute_loss(logits, targets)) != pytest.approx(
        float(uniform)
    )


def test_compute_loss_all_masked_is_zero() -> None:
    heads = IndexPredictionHeads(
        d_model=8, codebook_size=4, num_codebooks=2, mode="parallel"
    )
    logits = heads(torch.randn(2, 3, 8))
    targets = torch.zeros(2, 3, 2, dtype=torch.long)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    loss = heads.compute_loss(logits, targets, mask=mask)
    assert float(loss) == 0.0


def test_index_heads_reject_invalid_mode_and_empty_depth() -> None:
    with pytest.raises(ValueError, match="index prediction mode"):
        IndexPredictionHeads(d_model=8, codebook_size=4, num_codebooks=1, mode="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_codebooks"):
        depth_loss_weights(0)
    weights = depth_loss_weights(1)
    assert weights.tolist() == pytest.approx([1.0])


def test_two_dimensional_hidden_squeezes_time() -> None:
    heads = IndexPredictionHeads(
        d_model=8, codebook_size=4, num_codebooks=2, mode="parallel"
    )
    logits = heads(torch.randn(3, 8))
    for item in logits:
        assert item.shape == (3, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d_model": 0, "codebook_size": 4, "num_codebooks": 1},
        {"d_model": 8, "codebook_size": 1, "num_codebooks": 1},
        {"d_model": 8, "codebook_size": 4, "num_codebooks": 0},
    ],
)
def test_index_heads_reject_bad_sizes(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        IndexPredictionHeads(**kwargs)


def test_index_loss_rejects_the_wrong_book_count_and_rank() -> None:
    heads = IndexPredictionHeads(
        d_model=8, codebook_size=4, num_codebooks=2, mode="parallel"
    )
    hidden = torch.randn(2, 3, 8)
    logits = heads(hidden)
    targets = torch.zeros(2, 3, 2, dtype=torch.long)
    with pytest.raises(ValueError, match="logit tensors"):
        heads.compute_loss(logits[:1], targets)
    with pytest.raises(ValueError, match="B, D"):
        heads(hidden.unsqueeze(0))
