from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.text import Perplexity


def levenshtein_distance(seq_a: list[int], seq_b: list[int]) -> int:
    """Token-level edit distance (no torchmetrics equivalent for int sequences)."""
    if len(seq_a) < len(seq_b):
        return levenshtein_distance(seq_b, seq_a)

    if not seq_b:
        return len(seq_a)

    prev_row = list(range(len(seq_b) + 1))
    for i, token_a in enumerate(seq_a, start=1):
        current_row = [i]
        for j, token_b in enumerate(seq_b, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = prev_row[j] + 1
            replace_cost = prev_row[j - 1] + (token_a != token_b)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        prev_row = current_row

    return prev_row[-1]


def sequence_token_distribution(
    seq: list[int],
    num_classes: int,
) -> list[float]:
    """Empirical token-type distribution for a sequence."""
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if not seq:
        return [0.0] * num_classes

    counts = [0] * num_classes
    for token in seq:
        if token < 0 or token >= num_classes:
            raise ValueError(
                f"token {token} is out of range for num_classes={num_classes}"
            )
        counts[token] += 1

    inv_len = 1.0 / len(seq)
    return [count * inv_len for count in counts]


def kl_divergence(
    p: Sequence[float],
    q: Sequence[float],
    *,
    eps: float = 1e-12,
) -> float:
    """KL(P || Q) for discrete distributions ``p`` and ``q``."""
    if len(p) != len(q):
        raise ValueError("distributions must have the same length")

    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total += pi * math.log(pi / max(qi, eps))
    return total


def js_divergence(
    p: Sequence[float],
    q: Sequence[float],
    *,
    eps: float = 1e-12,
) -> float:
    """Jensen-Shannon divergence between discrete distributions ``p`` and ``q``."""
    if len(p) != len(q):
        raise ValueError("distributions must have the same length")

    mixture = [(pi + qi) * 0.5 for pi, qi in zip(p, q)]
    return 0.5 * kl_divergence(p, mixture, eps=eps) + 0.5 * kl_divergence(
        q, mixture, eps=eps
    )


def kl_divergence_sequences(
    seq_a: list[int],
    seq_b: list[int],
    num_classes: int,
) -> float:
    """KL divergence between empirical token distributions of two sequences."""
    p = sequence_token_distribution(seq_a, num_classes)
    q = sequence_token_distribution(seq_b, num_classes)
    return kl_divergence(p, q)


def js_divergence_sequences(
    seq_a: list[int],
    seq_b: list[int],
    num_classes: int,
) -> float:
    """JS divergence between empirical token distributions of two sequences."""
    p = sequence_token_distribution(seq_a, num_classes)
    q = sequence_token_distribution(seq_b, num_classes)
    return js_divergence(p, q)


def _masked_targets(
    targets: torch.Tensor,
    mask: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    masked = targets.clone()
    masked[~mask.bool()] = ignore_index
    return masked


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        return float(value.item())
    return float(value)


def codebook_gap_decomposition(
    *,
    pred_cosine: float,
    oracle_cosine: float,
) -> dict[str, float]:
    """Split embedding cosine into quantization ceiling vs index-predictor error."""
    return {
        "gap_quant": 1.0 - oracle_cosine,
        "gap_model": oracle_cosine - pred_cosine,
    }


class Metrics(nn.Module):
    """
    Online accumulator built on ``torchmetrics`` plus token-level sequence
    comparison metrics (Levenshtein, KL, JS on empirical token distributions).

    Call ``reset()`` at the start of an epoch, ``update_batch(...)`` per batch,
    then ``compute()`` or ``flatten()`` at the end.
    """

    def __init__(
        self,
        num_cabinets: int,
        feature_cardinalities: Sequence[int],
        pad_cabinet_id: int = 0,
        cabinet_token_offset: int = 0,
        condition_feature_offsets: Sequence[int] | None = None,
        track_rollout: bool = False,
        track_codebook: bool = False,
        track_embedding: bool = False,
        codebook_size: int | None = None,
        num_codebooks: int | None = None,
    ) -> None:
        super().__init__()
        self.num_cabinets = num_cabinets
        self.feature_cardinalities = list(feature_cardinalities)
        self.pad_cabinet_id = pad_cabinet_id
        self.cabinet_token_offset = cabinet_token_offset
        self.condition_feature_offsets = list(condition_feature_offsets or [])
        self.track_rollout = track_rollout
        self.track_codebook = track_codebook
        self.track_embedding = track_embedding or track_codebook
        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks

        self.loss = MeanMetric()
        self.cabinet_loss = MeanMetric()
        self.condition_loss = MeanMetric()

        self.cabinet_acc = MulticlassAccuracy(
            num_classes=num_cabinets,
            ignore_index=pad_cabinet_id,
            average="micro",
        )
        self.cabinet_acc_per_class = MulticlassAccuracy(
            num_classes=num_cabinets,
            ignore_index=pad_cabinet_id,
            average="none",
        )
        self.cabinet_perplexity = Perplexity(ignore_index=pad_cabinet_id)

        self.visit_acc = MeanMetric()
        self.condition_acc_metrics = nn.ModuleList(
            [
                MulticlassAccuracy(
                    num_classes=cardinality,
                    ignore_index=cardinality - 1,
                    average="micro",
                )
                for cardinality in self.feature_cardinalities
            ]
        )

        self.cabinet_levenshtein = MeanMetric()
        self.cabinet_levenshtein_norm = MeanMetric()
        self.cabinet_kl = MeanMetric()
        self.cabinet_js = MeanMetric()

        if track_rollout:
            self.rollout_acc = MulticlassAccuracy(
                num_classes=num_cabinets,
                ignore_index=pad_cabinet_id,
                average="micro",
            )
            self.rollout_levenshtein = MeanMetric()
            self.rollout_levenshtein_norm = MeanMetric()
            self.rollout_kl = MeanMetric()
            self.rollout_js = MeanMetric()
            self.visit_rollout_acc = MeanMetric()
            self.condition_rollout_acc = nn.ModuleList(
                [
                    MulticlassAccuracy(
                        num_classes=cardinality,
                        ignore_index=cardinality - 1,
                        average="micro",
                    )
                    for cardinality in self.feature_cardinalities
                ]
            )
        else:
            self.rollout_acc = None
            self.rollout_levenshtein = None
            self.rollout_levenshtein_norm = None
            self.rollout_kl = None
            self.rollout_js = None
            self.visit_rollout_acc = None
            self.condition_rollout_acc = None

        self.index_loss = MeanMetric() if track_codebook else None
        self.embedding_mse = MeanMetric() if self.track_embedding else None
        self.embedding_cosine = MeanMetric() if self.track_embedding else None
        self.free_embedding_cosine = MeanMetric() if track_codebook else None
        self.oracle_embedding_cosine = MeanMetric() if track_codebook else None
        self.oracle_readout_condition_acc = MeanMetric() if track_codebook else None
        self.rollout_embedding_cosine = (
            MeanMetric() if self.track_embedding and track_rollout else None
        )
        self.oracle_index_rollout_acc = (
            MulticlassAccuracy(
                num_classes=num_cabinets,
                ignore_index=pad_cabinet_id,
                average="micro",
            )
            if track_codebook and track_rollout
            else None
        )
        self.oracle_index_rollout_embedding_cosine = (
            MeanMetric() if track_codebook and track_rollout else None
        )
        if track_codebook:
            if codebook_size is None or num_codebooks is None:
                raise ValueError(
                    "track_codebook requires codebook_size and num_codebooks"
                )
            self.index_acc_metrics = nn.ModuleList(
                [
                    MulticlassAccuracy(num_classes=codebook_size, average="micro")
                    for _ in range(num_codebooks)
                ]
            )
            self.free_index_acc_metrics = nn.ModuleList(
                [
                    MulticlassAccuracy(num_classes=codebook_size, average="micro")
                    for _ in range(num_codebooks)
                ]
            )
        else:
            self.index_acc_metrics = nn.ModuleList()
            self.free_index_acc_metrics = nn.ModuleList()

    def reset(self) -> None:
        self.loss.reset()
        self.cabinet_loss.reset()
        self.condition_loss.reset()

        self.cabinet_acc.reset()
        self.cabinet_acc_per_class.reset()
        self.cabinet_perplexity.reset()

        for metric in self.condition_acc_metrics:
            metric.reset()
        self.visit_acc.reset()

        self.cabinet_levenshtein.reset()
        self.cabinet_levenshtein_norm.reset()
        self.cabinet_kl.reset()
        self.cabinet_js.reset()

        if self.rollout_acc is not None:
            self.rollout_acc.reset()
            self.rollout_levenshtein.reset()
            self.rollout_levenshtein_norm.reset()
            self.rollout_kl.reset()
            self.rollout_js.reset()
            self.visit_rollout_acc.reset()
            for metric in self.condition_rollout_acc:
                metric.reset()

        if self.index_loss is not None:
            self.index_loss.reset()
            for metric in self.index_acc_metrics:
                metric.reset()
            for metric in self.free_index_acc_metrics:
                metric.reset()
        if self.embedding_mse is not None:
            self.embedding_mse.reset()
            self.embedding_cosine.reset()
        if self.free_embedding_cosine is not None:
            self.free_embedding_cosine.reset()
        if self.oracle_embedding_cosine is not None:
            self.oracle_embedding_cosine.reset()
        if self.oracle_readout_condition_acc is not None:
            self.oracle_readout_condition_acc.reset()
        if self.rollout_embedding_cosine is not None:
            self.rollout_embedding_cosine.reset()
        if self.oracle_index_rollout_acc is not None:
            self.oracle_index_rollout_acc.reset()
            self.oracle_index_rollout_embedding_cosine.reset()

    def _update_condition_rollout(
        self,
        rollout_conditions: torch.Tensor | None,
        condition_targets: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> None:
        if rollout_conditions is None or self.condition_rollout_acc is None:
            return
        predicted = rollout_conditions[:, 1:, :].detach()
        visit_matches: list[torch.Tensor] = []
        for feature_idx, metric in enumerate(self.condition_rollout_acc):
            offset = self.condition_feature_offsets[feature_idx]
            pad_id = self.feature_cardinalities[feature_idx] - 1
            local_pred = predicted[:, :, feature_idx] - offset
            local_targets = condition_targets[:, :, feature_idx] - offset
            metric.update(
                local_pred,
                _masked_targets(local_targets, condition_mask, pad_id),
            )
            visit_matches.append(local_pred == local_targets)
        if (
            visit_matches
            and self.visit_rollout_acc is not None
            and bool(condition_mask.any())
        ):
            visit_hit = torch.stack(visit_matches, dim=0).all(dim=0)
            self.visit_rollout_acc.update(visit_hit[condition_mask].float())

    @torch.no_grad()
    def update(
        self,
        *,
        cabinet_logits: torch.Tensor,
        cabinet_targets: torch.Tensor,
        cabinet_mask: torch.Tensor,
        condition_logits: list[torch.Tensor],
        condition_targets: torch.Tensor,
        condition_mask: torch.Tensor,
        loss: float | None = None,
        cabinet_loss: float | None = None,
        condition_loss: float | None = None,
        rollout_cabinets: torch.Tensor | None = None,
        rollout_conditions: torch.Tensor | None = None,
        oracle_index_rollout_cabinets: torch.Tensor | None = None,
        index_loss: float | None = None,
        index_logits: list[torch.Tensor] | None = None,
        free_index_logits: list[torch.Tensor] | None = None,
        teacher_indices: torch.Tensor | None = None,
        index_mask: torch.Tensor | None = None,
        embedding_mse: float | None = None,
        embedding_cosine: float | None = None,
        free_embedding_cosine: float | None = None,
        oracle_embedding_cosine: float | None = None,
        oracle_readout_condition_acc: float | None = None,
        rollout_embedding_cosine: float | None = None,
        oracle_index_rollout_embedding_cosine: float | None = None,
    ) -> None:
        if loss is not None:
            self.loss.update(loss)
        if cabinet_loss is not None:
            self.cabinet_loss.update(cabinet_loss)
        if condition_loss is not None:
            self.condition_loss.update(condition_loss)

        cabinet_logits = cabinet_logits.detach()
        cabinet_preds = cabinet_logits.argmax(dim=-1)
        local_cabinet_targets = cabinet_targets - self.cabinet_token_offset
        masked_cabinet_targets = _masked_targets(
            local_cabinet_targets,
            cabinet_mask,
            self.pad_cabinet_id,
        )

        self.cabinet_acc.update(cabinet_preds, masked_cabinet_targets)
        self.cabinet_acc_per_class.update(cabinet_preds, masked_cabinet_targets)
        self.cabinet_perplexity.update(cabinet_logits, masked_cabinet_targets)
        self._update_sequence_comparison(
            cabinet_preds,
            local_cabinet_targets,
            cabinet_mask,
            self.cabinet_levenshtein,
            self.cabinet_levenshtein_norm,
            self.cabinet_kl,
            self.cabinet_js,
        )

        masked_condition_mask = condition_mask.bool()
        visit_matches: list[torch.Tensor] = []
        for feature_idx, logits_i in enumerate(condition_logits):
            logits_i = logits_i.detach()
            pad_id = self.feature_cardinalities[feature_idx] - 1
            targets_i = condition_targets[:, :, feature_idx]
            local_targets_i = targets_i - self.condition_feature_offsets[feature_idx]
            preds_i = logits_i.argmax(dim=-1)
            masked_targets_i = _masked_targets(
                local_targets_i, masked_condition_mask, pad_id
            )

            self.condition_acc_metrics[feature_idx].update(preds_i, masked_targets_i)
            visit_matches.append(preds_i == local_targets_i)
        if visit_matches and bool(masked_condition_mask.any()):
            visit_hit = torch.stack(visit_matches, dim=0).all(dim=0)
            self.visit_acc.update(visit_hit[masked_condition_mask].float())

        if rollout_cabinets is not None and self.rollout_acc is not None:
            rollout_cabinets = rollout_cabinets.detach()
            local_rollout_cabinets = rollout_cabinets - self.cabinet_token_offset
            masked_rollout_targets = _masked_targets(
                local_cabinet_targets,
                cabinet_mask,
                self.pad_cabinet_id,
            )
            self.rollout_acc.update(local_rollout_cabinets, masked_rollout_targets)
            self._update_condition_rollout(
                rollout_conditions, condition_targets, masked_condition_mask
            )
            self._update_sequence_comparison(
                local_rollout_cabinets,
                local_cabinet_targets,
                cabinet_mask,
                self.rollout_levenshtein,
                self.rollout_levenshtein_norm,
                self.rollout_kl,
                self.rollout_js,
            )
        if (
            oracle_index_rollout_cabinets is not None
            and self.oracle_index_rollout_acc is not None
        ):
            local_oracle_rollout = (
                oracle_index_rollout_cabinets.detach() - self.cabinet_token_offset
            )
            masked_rollout_targets = _masked_targets(
                local_cabinet_targets,
                cabinet_mask,
                self.pad_cabinet_id,
            )
            self.oracle_index_rollout_acc.update(
                local_oracle_rollout,
                masked_rollout_targets,
            )

        if self.track_embedding:
            if embedding_mse is not None and self.embedding_mse is not None:
                self.embedding_mse.update(embedding_mse)
            if embedding_cosine is not None and self.embedding_cosine is not None:
                self.embedding_cosine.update(embedding_cosine)
            if (
                free_embedding_cosine is not None
                and self.free_embedding_cosine is not None
            ):
                self.free_embedding_cosine.update(free_embedding_cosine)
            if (
                oracle_embedding_cosine is not None
                and self.oracle_embedding_cosine is not None
            ):
                self.oracle_embedding_cosine.update(oracle_embedding_cosine)
            if (
                oracle_readout_condition_acc is not None
                and self.oracle_readout_condition_acc is not None
            ):
                self.oracle_readout_condition_acc.update(oracle_readout_condition_acc)
            if (
                rollout_embedding_cosine is not None
                and self.rollout_embedding_cosine is not None
            ):
                self.rollout_embedding_cosine.update(rollout_embedding_cosine)
            if (
                oracle_index_rollout_embedding_cosine is not None
                and self.oracle_index_rollout_embedding_cosine is not None
            ):
                self.oracle_index_rollout_embedding_cosine.update(
                    oracle_index_rollout_embedding_cosine
                )

        if (
            self.track_codebook
            and index_logits is not None
            and teacher_indices is not None
        ):
            if index_loss is not None and self.index_loss is not None:
                self.index_loss.update(index_loss)
            mask = (
                index_mask.bool()
                if index_mask is not None
                else torch.ones(teacher_indices.shape[:-1], dtype=torch.bool)
            )
            for book_idx, logits_i in enumerate(index_logits):
                preds_i = logits_i.detach().argmax(dim=-1)
                targets_i = teacher_indices[..., book_idx]
                valid_preds = preds_i[mask]
                valid_targets = targets_i[mask]
                if valid_targets.numel() > 0:
                    self.index_acc_metrics[book_idx].update(valid_preds, valid_targets)
            if free_index_logits is not None:
                for book_idx, logits_i in enumerate(free_index_logits):
                    preds_i = logits_i.detach().argmax(dim=-1)
                    targets_i = teacher_indices[..., book_idx]
                    valid_preds = preds_i[mask]
                    valid_targets = targets_i[mask]
                    if valid_targets.numel() > 0:
                        self.free_index_acc_metrics[book_idx].update(
                            valid_preds,
                            valid_targets,
                        )

    @torch.no_grad()
    def update_batch(
        self,
        batch: dict[str, torch.Tensor],
        outputs: dict[str, Any],
        *,
        rollout_cabinets: torch.Tensor | None = None,
        rollout_conditions: torch.Tensor | None = None,
        rollout_embedding_cosine: float | None = None,
        oracle_index_rollout_cabinets: torch.Tensor | None = None,
        oracle_index_rollout_embedding_cosine: float | None = None,
    ) -> None:
        loss_value = outputs["loss"]
        cabinet_loss_value = outputs["cabinet_loss"]
        condition_loss_value = outputs["condition_loss"]

        self.update(
            cabinet_logits=outputs["cabinet_logits"],
            cabinet_targets=batch["cabinets"],
            cabinet_mask=batch["cabinet_mask"],
            condition_logits=outputs["condition_logits"],
            condition_targets=batch["conditions"][:, 1:, :],
            condition_mask=batch["condition_mask"][:, 1:],
            loss=float(
                loss_value.item() if torch.is_tensor(loss_value) else loss_value
            ),
            cabinet_loss=float(
                cabinet_loss_value.item()
                if torch.is_tensor(cabinet_loss_value)
                else cabinet_loss_value
            ),
            condition_loss=float(
                condition_loss_value.item()
                if torch.is_tensor(condition_loss_value)
                else condition_loss_value
            ),
            rollout_cabinets=rollout_cabinets,
            rollout_conditions=rollout_conditions,
            oracle_index_rollout_cabinets=oracle_index_rollout_cabinets,
            index_loss=_optional_float(outputs.get("index_loss")),
            index_logits=outputs.get("index_logits"),
            free_index_logits=outputs.get("free_index_logits"),
            teacher_indices=outputs.get("teacher_indices"),
            index_mask=(
                batch["condition_mask"][:, 1:]
                if batch.get("condition_mask") is not None
                else None
            ),
            embedding_mse=_optional_float(outputs.get("embedding_mse")),
            embedding_cosine=_optional_float(outputs.get("embedding_cosine")),
            free_embedding_cosine=_optional_float(outputs.get("free_embedding_cosine")),
            oracle_embedding_cosine=_optional_float(
                outputs.get("oracle_embedding_cosine")
            ),
            oracle_readout_condition_acc=_optional_float(
                outputs.get("oracle_readout_condition_acc")
            ),
            rollout_embedding_cosine=rollout_embedding_cosine,
            oracle_index_rollout_embedding_cosine=(
                oracle_index_rollout_embedding_cosine
            ),
        )

    def _update_sequence_comparison(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        distance_metric: MeanMetric,
        normalized_metric: MeanMetric,
        kl_metric: MeanMetric,
        js_metric: MeanMetric,
    ) -> None:
        for batch_idx in range(targets.size(0)):
            valid_mask = mask[batch_idx].bool()
            valid_len = int(valid_mask.sum().item())
            if valid_len == 0:
                continue

            target_seq = targets[batch_idx, :valid_len].tolist()
            pred_seq = preds[batch_idx, :valid_len].tolist()
            distance = float(levenshtein_distance(target_seq, pred_seq))

            distance_metric.update(distance)
            normalized_metric.update(distance / valid_len)
            kl_metric.update(
                kl_divergence_sequences(target_seq, pred_seq, self.num_cabinets)
            )
            js_metric.update(
                js_divergence_sequences(target_seq, pred_seq, self.num_cabinets)
            )

    @staticmethod
    def _mean(values: list[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    def compute(self) -> dict[str, Any]:
        per_class_accuracy: dict[int, float] = {}
        for class_idx, acc in enumerate(self.cabinet_acc_per_class.compute()):
            if class_idx == self.pad_cabinet_id:
                continue
            if torch.isfinite(acc):
                per_class_accuracy[class_idx] = float(acc)

        per_feature_accuracy = {
            feature_idx: float(metric.compute())
            for feature_idx, metric in enumerate(self.condition_acc_metrics)
        }
        condition_loss = float(self.condition_loss.compute())

        result: dict[str, Any] = {
            "loss": float(self.loss.compute()),
            "cabinet_loss": float(self.cabinet_loss.compute()),
            "condition_loss": condition_loss,
            "cabinet_acc": float(self.cabinet_acc.compute()),
            "condition_acc": self._mean(
                [float(metric.compute()) for metric in self.condition_acc_metrics]
            ),
            "cabinet_perplexity": float(self.cabinet_perplexity.compute()),
            "condition_perplexity": math.exp(condition_loss),
            "cabinet_levenshtein": float(self.cabinet_levenshtein.compute()),
            "cabinet_levenshtein_norm": float(self.cabinet_levenshtein_norm.compute()),
            "cabinet_kl": float(self.cabinet_kl.compute()),
            "cabinet_js": float(self.cabinet_js.compute()),
            "per_class_accuracy": per_class_accuracy,
            "per_feature_accuracy": per_feature_accuracy,
            "visit_acc": float(self.visit_acc.compute()),
        }

        if self.track_rollout and self.rollout_acc is not None:
            rollout_features = [
                float(metric.compute()) for metric in self.condition_rollout_acc
            ]
            result["condition_rollout_acc"] = self._mean(rollout_features)
            result["per_feature_rollout_accuracy"] = {
                feature_idx: acc for feature_idx, acc in enumerate(rollout_features)
            }
            result["visit_rollout_acc"] = float(self.visit_rollout_acc.compute())
            result["cabinet_rollout_acc"] = float(self.rollout_acc.compute())
            result["cabinet_rollout_levenshtein"] = float(
                self.rollout_levenshtein.compute()
            )
            result["cabinet_rollout_levenshtein_norm"] = float(
                self.rollout_levenshtein_norm.compute()
            )
            result["cabinet_rollout_kl"] = float(self.rollout_kl.compute())
            result["cabinet_rollout_js"] = float(self.rollout_js.compute())

        if self.track_embedding:
            result["embedding_mse"] = float(self.embedding_mse.compute())
            result["embedding_cosine"] = float(self.embedding_cosine.compute())
            if self.rollout_embedding_cosine is not None:
                result["rollout_embedding_cosine"] = float(
                    self.rollout_embedding_cosine.compute()
                )

        if self.track_codebook:
            per_book = [float(metric.compute()) for metric in self.index_acc_metrics]
            free_per_book = [
                float(metric.compute()) for metric in self.free_index_acc_metrics
            ]
            pred_cosine = float(self.embedding_cosine.compute())
            free_pred_cosine = float(self.free_embedding_cosine.compute())
            oracle_cosine = float(self.oracle_embedding_cosine.compute())
            result["index_loss"] = float(self.index_loss.compute())
            result["index_acc"] = self._mean(per_book)
            result["free_index_acc"] = self._mean(free_per_book)
            result["index_acc_per_book"] = {
                book_idx: acc for book_idx, acc in enumerate(per_book)
            }
            result["free_index_acc_per_book"] = {
                book_idx: acc for book_idx, acc in enumerate(free_per_book)
            }
            result["free_embedding_cosine"] = free_pred_cosine
            result["oracle_embedding_cosine"] = oracle_cosine
            result["oracle_readout_condition_acc"] = float(
                self.oracle_readout_condition_acc.compute()
            )
            if self.oracle_index_rollout_acc is not None:
                result["cabinet_oracle_index_rollout_acc"] = float(
                    self.oracle_index_rollout_acc.compute()
                )
                result["oracle_index_rollout_embedding_cosine"] = float(
                    self.oracle_index_rollout_embedding_cosine.compute()
                )
            result.update(
                codebook_gap_decomposition(
                    pred_cosine=pred_cosine,
                    oracle_cosine=oracle_cosine,
                )
            )
            result["gap_model_free"] = oracle_cosine - free_pred_cosine

        return result

    def flatten(self, prefix: str = "") -> dict[str, float]:
        computed = self.compute()
        flat: dict[str, float] = {}

        scalar_keys = [
            "loss",
            "cabinet_loss",
            "condition_loss",
            "cabinet_acc",
            "condition_acc",
            "visit_acc",
            "cabinet_perplexity",
            "condition_perplexity",
            "cabinet_levenshtein",
            "cabinet_levenshtein_norm",
            "cabinet_kl",
            "cabinet_js",
            "visit_rollout_acc",
            "condition_rollout_acc",
            "cabinet_rollout_acc",
            "cabinet_rollout_levenshtein",
            "cabinet_rollout_levenshtein_norm",
            "cabinet_rollout_kl",
            "cabinet_rollout_js",
            "index_loss",
            "index_acc",
            "free_index_acc",
            "embedding_mse",
            "embedding_cosine",
            "free_embedding_cosine",
            "oracle_embedding_cosine",
            "oracle_readout_condition_acc",
            "rollout_embedding_cosine",
            "cabinet_oracle_index_rollout_acc",
            "oracle_index_rollout_embedding_cosine",
            "gap_quant",
            "gap_model",
            "gap_model_free",
        ]

        for key in scalar_keys:
            value = computed.get(key)
            if value is not None:
                flat[f"{prefix}{key}"] = float(value)

        for class_id, acc in computed["per_class_accuracy"].items():
            flat[f"{prefix}cab_acc_{class_id}"] = float(acc)

        for feature_idx, acc in computed["per_feature_accuracy"].items():
            flat[f"{prefix}cond_acc_{feature_idx}"] = float(acc)

        for feature_idx, acc in computed.get(
            "per_feature_rollout_accuracy", {}
        ).items():
            flat[f"{prefix}cond_rollout_acc_{feature_idx}"] = float(acc)

        for book_idx, acc in computed.get("index_acc_per_book", {}).items():
            flat[f"{prefix}index_acc_book_{book_idx}"] = float(acc)
        for book_idx, acc in computed.get("free_index_acc_per_book", {}).items():
            flat[f"{prefix}free_index_acc_book_{book_idx}"] = float(acc)

        return flat
