from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoders.medical_sequence_encoder import MedicalTokenEncoders
from medical_transformer.quantization.metrics_q import (
    cosine_similarity,
    reconstruction_mse,
)
from medical_transformer.quantization.rvq import ResidualVectorQuantizer
from medical_transformer.trajectory_backbone import BackboneOutput, TrajectoryBackbone
from decoders.condition_decoder import ConditionDecoder
from decoders.condition_regression import (
    ConditionRegressionHead,
    regression_vector_loss,
)
from decoders.index_decoder import IndexPredictionHeads


class TransformerWrapper(nn.Module):
    _READOUT_LOSS_WEIGHT = 1.0
    """
    Universal trajectory model shell.

    Wraps:
      - MedicalTokenEncoders
      - a TrajectoryBackbone (interleaved or dual-stream cross-attention)
      - MedicalOutputHeads

    Sequence convention:
      c0, a0, c1, a1, ..., a_{T-1}, cT

    Shapes:
      conditions:   [B, Tc, F]
      cabinets:     [B, Tk]
      padding_mask: [B, T_total] where T_total = Tc + Tk and True means PAD
                    (interleaved backbone only)

    Required relation:
      Tc == Tk + 1
    """

    def __init__(
        self,
        token_encoders: nn.Module,
        backbone: TrajectoryBackbone,
        output_heads: nn.Module,
        *,
        quantizer: ResidualVectorQuantizer | None = None,
        index_heads: IndexPredictionHeads | None = None,
        regression_head: ConditionRegressionHead | None = None,
        vector_readout: ConditionDecoder | None = None,
        freeze_quantizer: bool = True,
        freeze_encoder: bool = True,
        index_loss_weight: float = 1.0,
        regression_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if (quantizer is None) ^ (index_heads is None):
            raise ValueError("quantizer and index_heads must be provided together")
        if regression_head is not None and (
            quantizer is not None or index_heads is not None
        ):
            raise ValueError("regression_head cannot be combined with codebook modules")
        needs_vector_readout = quantizer is not None or regression_head is not None
        if needs_vector_readout and vector_readout is None:
            raise ValueError(
                "vector_readout is required for codebook and regression models"
            )
        if vector_readout is not None and not needs_vector_readout:
            raise ValueError(
                "vector_readout is only used with codebook or regression heads"
            )
        self.token_encoders = token_encoders
        self.backbone = backbone
        self.output_heads = output_heads
        self.quantizer = quantizer
        self.index_heads = index_heads
        self.regression_head = regression_head
        self.vector_readout = vector_readout
        self.index_loss_weight = index_loss_weight
        self.regression_loss_weight = regression_loss_weight
        self.phase_a_report: dict[str, Any] | None = None
        self.pad_cabinet_id = 0
        self._freeze_quantizer = freeze_quantizer and quantizer is not None
        self._freeze_encoder = freeze_encoder and (
            quantizer is not None or regression_head is not None
        )
        if self._freeze_quantizer:
            quantizer.eval()
            for param in quantizer.parameters():
                param.requires_grad = False
        if self._freeze_encoder:
            for param in self._token_encoders.condition_encoder.parameters():
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self._freeze_quantizer and self.quantizer is not None:
            self.quantizer.eval()
        if self._freeze_encoder:
            self._token_encoders.condition_encoder.eval()
        return self

    @property
    def _token_encoders(self) -> MedicalTokenEncoders:
        encoders = self.token_encoders
        if not isinstance(encoders, MedicalTokenEncoders):
            raise TypeError("token_encoders must be MedicalTokenEncoders")
        return encoders

    @property
    def uses_codebook_conditions(self) -> bool:
        return self.quantizer is not None and self.index_heads is not None

    @property
    def uses_injected_condition_vectors(self) -> bool:
        return self.uses_codebook_conditions or self.regression_head is not None

    def _encode_token_sequences(
        self,
        conditions: torch.Tensor,
        cabinets: torch.Tensor,
        *,
        condition_embeddings: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if condition_embeddings is None:
            condition_tokens = self._token_encoders.encode_conditions(conditions)
        else:
            condition_tokens = condition_embeddings
        cabinet_tokens = self._token_encoders.encode_cabinets(cabinets)
        return condition_tokens, cabinet_tokens

    def _forward_representations(
        self,
        conditions: torch.Tensor,
        cabinets: torch.Tensor,
        *,
        condition_mask: Optional[torch.Tensor] = None,
        cabinet_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        condition_embeddings: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        condition_tokens, cabinet_tokens = self._encode_token_sequences(
            conditions,
            cabinets,
            condition_embeddings=condition_embeddings,
        )
        return self.backbone(
            condition_tokens,
            cabinet_tokens,
            condition_mask=condition_mask,
            cabinet_mask=cabinet_mask,
            padding_mask=padding_mask,
        )

    def _predict_next_cabinet_logits(
        self,
        conditions: torch.Tensor,
        cabinets: torch.Tensor,
        *,
        condition_mask: Optional[torch.Tensor] = None,
        cabinet_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        condition_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict the next cabinet from the latest condition token (c_{Tk})."""
        reps = self._forward_representations(
            conditions,
            cabinets,
            condition_mask=condition_mask,
            cabinet_mask=cabinet_mask,
            padding_mask=padding_mask,
            condition_embeddings=condition_embeddings,
        )
        return self.output_heads.cabinet_decoder(reps.condition_context[:, -1, :])

    def _predict_next_condition_logits(
        self,
        conditions: torch.Tensor,
        cabinets: torch.Tensor,
        *,
        condition_mask: Optional[torch.Tensor] = None,
        cabinet_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        condition_embeddings: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        """
        Predict the next condition from the latest cabinet token (a_{Tk-1}).

        `conditions` must already include a placeholder for the unknown next
        condition so that Tc == Tk + 1.
        """
        reps = self._forward_representations(
            conditions,
            cabinets,
            condition_mask=condition_mask,
            cabinet_mask=cabinet_mask,
            padding_mask=padding_mask,
            condition_embeddings=condition_embeddings,
        )
        return self.output_heads.condition_decoder(reps.next_condition_hidden[:, -1, :])

    def _assemble_next_condition(
        self,
        conditions: torch.Tensor,
        cabinets: torch.Tensor,
        condition_embeddings: torch.Tensor,
        dummy_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(next_condition_ids, v_hat)`` from codebook or regression heads."""
        if not self.uses_injected_condition_vectors:
            raise RuntimeError(
                "vector condition generation requires codebook or regression heads"
            )
        dummy_emb = torch.zeros(
            condition_embeddings.size(0),
            1,
            condition_embeddings.size(-1),
            device=condition_embeddings.device,
            dtype=condition_embeddings.dtype,
        )
        conditions_with_pad = torch.cat([conditions, dummy_ids], dim=1)
        embeddings_with_pad = torch.cat([condition_embeddings, dummy_emb], dim=1)
        reps = self._forward_representations(
            conditions_with_pad,
            cabinets,
            condition_embeddings=embeddings_with_pad,
        )
        hidden = reps.next_condition_hidden[:, -1, :]
        if self.regression_head is not None:
            v_hat = self.regression_head(hidden)
        else:
            if self.quantizer is None or self.index_heads is None:
                raise RuntimeError(
                    "codebook condition generation requires quantizer heads"
                )
            index_logits = self.index_heads(
                hidden,
                codebooks=self.quantizer.codebooks,
            )
            indices = torch.stack(
                [logits.argmax(dim=-1) for logits in index_logits], dim=-1
            )
            v_hat = self.quantizer.decode(indices)
        next_ids = self._readout_condition_ids(v_hat)
        return next_ids, v_hat

    def _readout_condition_ids(self, vectors: torch.Tensor) -> torch.Tensor:
        if self.vector_readout is None:
            raise RuntimeError(
                "vector readout is required to recover condition ids from assembled vectors"
            )
        feature_logits = self.vector_readout(vectors)
        next_local = torch.stack(
            [logits_i.argmax(dim=-1) for logits_i in feature_logits],
            dim=-1,
        )
        return self._token_encoders.local_to_global_conditions(next_local)

    @torch.no_grad()
    def generate(
        self,
        initial_conditions: torch.Tensor,
        max_steps: int,
        condition_pad_ids: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        oracle_conditions: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Autoregressively generate cabinets and subsequent conditions.

        Args:
            initial_conditions: [B, F] or [B, 1, F] — starting patient condition c0.
            max_steps: number of cabinet steps to generate.
            condition_pad_ids: [F] encoded PAD ids per feature (usually n_states).
            padding_mask: optional interleaved padding mask for fixed-length batches.
            oracle_conditions: optional [B, max_steps, F] ground-truth next
                conditions. Codebook diagnostics inject their quantized vectors
                instead of predicted indices.

        Returns:
            conditions: [B, max_steps + 1, F]
            cabinets:   [B, max_steps]
        """
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.uses_injected_condition_vectors and padding_mask is not None:
            raise ValueError(
                "padding_mask is not supported for vector-condition generation; "
                "generate uses an active fixed horizon and evaluation masks outputs"
            )
        if oracle_conditions is not None:
            if not self.uses_codebook_conditions:
                raise ValueError("oracle_conditions requires a codebook model")
            expected = (initial_conditions.size(0), max_steps)
            if oracle_conditions.shape[:2] != expected:
                raise ValueError(
                    "oracle_conditions must have shape [B, max_steps, F], "
                    f"got {tuple(oracle_conditions.shape)}"
                )

        if initial_conditions.dim() == 3:
            if initial_conditions.size(1) != 1:
                raise ValueError(
                    "initial_conditions with shape [B, 1, F] must have sequence length 1"
                )
            initial_conditions = initial_conditions.squeeze(1)

        if initial_conditions.dim() != 2:
            raise ValueError(
                "initial_conditions must have shape [B, F] or [B, 1, F], "
                f"got {tuple(initial_conditions.shape)}"
            )

        batch_size, _ = initial_conditions.shape
        device = initial_conditions.device
        conditions = initial_conditions.unsqueeze(1)
        cabinets = torch.empty(batch_size, 0, dtype=torch.long, device=device)
        pad_row = condition_pad_ids.to(device=device).view(1, -1).expand(batch_size, -1)
        condition_embeddings = None
        if self.uses_injected_condition_vectors:
            condition_embeddings = self._token_encoders.encode_conditions(conditions)

        for step_idx in range(max_steps):
            next_cabinet_local = self._predict_next_cabinet_logits(
                conditions,
                cabinets,
                padding_mask=padding_mask,
                condition_embeddings=condition_embeddings,
            ).argmax(dim=-1)
            next_cabinet = self._token_encoders.local_to_global_cabinets(
                next_cabinet_local
            )
            cabinets = torch.cat([cabinets, next_cabinet.unsqueeze(1)], dim=1)

            if condition_embeddings is None:
                conditions_with_pad = torch.cat(
                    [conditions, pad_row.unsqueeze(1)], dim=1
                )
                condition_logits = self._predict_next_condition_logits(
                    conditions_with_pad,
                    cabinets,
                    padding_mask=padding_mask,
                )
                next_condition_local = torch.stack(
                    [logits_i.argmax(dim=-1) for logits_i in condition_logits],
                    dim=-1,
                )
                next_condition = self._token_encoders.local_to_global_conditions(
                    next_condition_local
                )
            else:
                if oracle_conditions is None:
                    next_condition, v_hat = self._assemble_next_condition(
                        conditions,
                        cabinets,
                        condition_embeddings,
                        dummy_ids=pad_row.unsqueeze(1),
                    )
                else:
                    assert self.quantizer is not None
                    target_vector = self._token_encoders.encode_conditions(
                        oracle_conditions[:, step_idx, :]
                    )
                    oracle_indices = self.quantizer.encode(target_vector)
                    v_hat = self.quantizer.decode(oracle_indices)
                    next_condition = self._readout_condition_ids(v_hat)
                condition_embeddings = torch.cat(
                    [condition_embeddings, v_hat.unsqueeze(1)], dim=1
                )
            conditions = torch.cat([conditions, next_condition.unsqueeze(1)], dim=1)

        result = {
            "conditions": conditions,
            "cabinets": cabinets,
        }
        if condition_embeddings is not None:
            result["condition_embeddings"] = condition_embeddings
        return result

    def forward(
        self,
        conditions: torch.Tensor,
        cabinets: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        *,
        condition_mask: Optional[torch.Tensor] = None,
        cabinet_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, object]:
        reps = self._forward_representations(
            conditions,
            cabinets,
            condition_mask=condition_mask,
            cabinet_mask=cabinet_mask,
            padding_mask=padding_mask,
        )
        outputs: dict[str, object] = {
            "cabinet_logits": self.output_heads.cabinet_decoder(reps.cabinet_hidden),
            "condition_logits": self.output_heads.condition_decoder(
                reps.next_condition_hidden
            ),
            "next_condition_hidden": reps.next_condition_hidden,
        }
        if self.uses_injected_condition_vectors:
            outputs["condition_embeddings"] = self._token_encoders.encode_conditions(
                conditions
            )
        return outputs

    def compute_cabinet_loss(
        self,
        cabinet_logits: torch.Tensor,  # [B, Tk, V]
        cabinet_targets: torch.Tensor,  # [B, Tk]
        cabinet_mask: torch.Tensor,  # [B, Tk] bool, True for valid targets
    ) -> torch.Tensor:
        B, Tk, V = cabinet_logits.shape
        cabinet_mask = cabinet_mask.bool()
        if cabinet_mask.sum() == 0:
            return cabinet_logits.sum() * 0.0

        local_targets = self._token_encoders.global_to_local_cabinets(cabinet_targets)
        loss = F.cross_entropy(
            cabinet_logits.reshape(B * Tk, V),
            local_targets.reshape(B * Tk),
            ignore_index=self.pad_cabinet_id,
            reduction="none",
        ).reshape(B, Tk)
        return loss[cabinet_mask].mean()

    def compute_condition_loss(
        self,
        condition_logits: list[torch.Tensor],
        condition_targets: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> torch.Tensor:
        condition_mask = condition_mask.bool()
        if condition_mask.sum() == 0:
            return sum(logits.sum() for logits in condition_logits) * 0.0

        total_loss = 0.0
        total_count = 0

        for feature_idx, logits_i in enumerate(condition_logits):
            targets_i = condition_targets[:, :, feature_idx]
            local_targets_i = (
                targets_i - self._token_encoders.condition_feature_offsets[feature_idx]
            )
            B, Tk, Ci = logits_i.shape
            pad_id = Ci - 1

            loss_i = F.cross_entropy(
                logits_i.reshape(B * Tk, Ci),
                local_targets_i.reshape(B * Tk),
                ignore_index=pad_id,
                reduction="none",
            ).reshape(B, Tk)

            masked_loss = loss_i[condition_mask]
            total_loss += masked_loss.sum()
            total_count += masked_loss.numel()

        return total_loss / total_count

    def _vector_readout_loss(
        self,
        vectors: torch.Tensor,
        condition_targets: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy of discrete features from stop-grad encoder-space vectors."""
        if self.vector_readout is None:
            raise RuntimeError(
                "vector readout is required to train assembled-vector decoding"
            )
        logits = self.vector_readout(vectors.detach())
        return self.compute_condition_loss(
            logits,
            condition_targets,
            condition_mask,
        )

    def condition_accuracy_from_vectors(
        self,
        vectors: torch.Tensor,
        condition_targets: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Mean per-feature readout accuracy for already assembled vectors."""
        valid = condition_mask.bool()
        if valid.sum() == 0:
            return vectors.sum() * 0.0
        if self.vector_readout is None:
            raise RuntimeError(
                "vector readout is required to score assembled condition vectors"
            )
        local_targets = self._token_encoders.global_to_local_conditions(
            condition_targets
        )
        feature_logits = self.vector_readout(vectors)
        feature_acc = [
            (logits.argmax(dim=-1)[valid] == local_targets[..., idx][valid])
            .float()
            .mean()
            for idx, logits in enumerate(feature_logits)
        ]
        return torch.stack(feature_acc).mean()

    def compute_losses(
        self,
        batch: dict[str, torch.Tensor],
        cabinet_loss_weight: float = 1.0,
        condition_loss_weight: float = 1.0,
        index_loss_weight: float | None = None,
        regression_loss_weight: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Expects batch keys:
          conditions:      [B, Tc, F]
          cabinets:        [B, Tk]
          padding_mask:    [B, T_total]
          cabinet_mask:    [B, Tk]
          condition_mask:  [B, Tc]

        Target convention:
          next-cabinet targets = cabinets
          next-condition targets = conditions[:, 1:, :]
        """
        outputs = self.forward(
            conditions=batch["conditions"],
            cabinets=batch["cabinets"],
            padding_mask=batch.get("padding_mask"),
            condition_mask=batch.get("condition_mask"),
            cabinet_mask=batch.get("cabinet_mask"),
        )

        cabinet_logits = outputs["cabinet_logits"]  # [B, Tk, V]
        condition_logits = outputs["condition_logits"]  # list[[B, Tk, Ci]]

        cabinet_targets = batch["cabinets"]  # [B, Tk]
        cabinet_mask = batch["cabinet_mask"]  # [B, Tk]

        condition_targets = batch["conditions"][:, 1:, :]  # [B, Tk, F]
        condition_mask = batch["condition_mask"][:, 1:]  # [B, Tk]

        cabinet_loss = self.compute_cabinet_loss(
            cabinet_logits=cabinet_logits,
            cabinet_targets=cabinet_targets,
            cabinet_mask=cabinet_mask,
        )

        condition_loss = self.compute_condition_loss(
            condition_logits=condition_logits,
            condition_targets=condition_targets,
            condition_mask=condition_mask,
        )

        total_loss = (
            cabinet_loss_weight * cabinet_loss + condition_loss_weight * condition_loss
        )

        index_loss = cabinet_loss.new_zeros(())
        readout_loss = cabinet_loss.new_zeros(())
        if self.uses_codebook_conditions:
            assert self.quantizer is not None and self.index_heads is not None
            weight = (
                self.index_loss_weight
                if index_loss_weight is None
                else index_loss_weight
            )
            with torch.no_grad():
                target_vectors = self._token_encoders.encode_conditions(
                    condition_targets
                )
                teacher_indices = self.quantizer.encode(target_vectors)
            hidden = outputs["next_condition_hidden"]
            cpu_rng = torch.get_rng_state()
            cuda_rng = (
                torch.cuda.get_rng_state(hidden.device)
                if hidden.device.type == "cuda"
                else None
            )
            index_logits = self.index_heads(
                hidden,
                teacher_indices=teacher_indices,
                codebooks=self.quantizer.codebooks,
            )
            index_loss = self.index_heads.compute_loss(
                index_logits,
                teacher_indices,
                mask=condition_mask,
            )
            total_loss = total_loss + weight * index_loss
            predicted_indices = torch.stack(
                [logits.argmax(dim=-1) for logits in index_logits], dim=-1
            )
            reconstructed = self.quantizer.decode(predicted_indices)
            with torch.no_grad():
                # Same dropout mask as the teacher forward so free-running
                # metrics isolate argmax vs teacher indices, not RNG.
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, hidden.device)
                free_index_logits = self.index_heads(
                    hidden.detach(),
                    codebooks=self.quantizer.codebooks,
                )
                free_predicted_indices = torch.stack(
                    [logits.argmax(dim=-1) for logits in free_index_logits],
                    dim=-1,
                )
                free_reconstructed = self.quantizer.decode(free_predicted_indices)
            oracle_reconstructed = self.quantizer.decode(teacher_indices)
            embedding_mse = reconstruction_mse(
                target_vectors, reconstructed, mask=condition_mask
            )
            embedding_cosine = cosine_similarity(
                target_vectors, reconstructed, mask=condition_mask
            )
            free_embedding_cosine = cosine_similarity(
                target_vectors, free_reconstructed, mask=condition_mask
            )
            oracle_embedding_cosine = cosine_similarity(
                target_vectors, oracle_reconstructed, mask=condition_mask
            )
            oracle_readout_condition_acc = self.condition_accuracy_from_vectors(
                oracle_reconstructed,
                condition_targets,
                condition_mask,
            )
            readout_loss = 0.5 * (
                self._vector_readout_loss(
                    target_vectors, condition_targets, condition_mask
                )
                + self._vector_readout_loss(
                    oracle_reconstructed, condition_targets, condition_mask
                )
            )
            total_loss = total_loss + self._READOUT_LOSS_WEIGHT * readout_loss

        regression_loss = cabinet_loss.new_zeros(())
        if self.regression_head is not None:
            weight = (
                self.regression_loss_weight
                if regression_loss_weight is None
                else regression_loss_weight
            )
            with torch.no_grad():
                target_vectors = self._token_encoders.encode_conditions(
                    condition_targets
                )
            predicted = self.regression_head(outputs["next_condition_hidden"])
            regression_loss = regression_vector_loss(
                predicted, target_vectors, mask=condition_mask
            )
            total_loss = total_loss + weight * regression_loss
            readout_loss = self._vector_readout_loss(
                target_vectors, condition_targets, condition_mask
            )
            total_loss = total_loss + self._READOUT_LOSS_WEIGHT * readout_loss
            embedding_mse = reconstruction_mse(
                target_vectors, predicted, mask=condition_mask
            )
            embedding_cosine = cosine_similarity(
                target_vectors, predicted, mask=condition_mask
            )

        result = {
            "loss": total_loss,
            "cabinet_loss": cabinet_loss,
            "condition_loss": condition_loss,
            "index_loss": index_loss,
            "regression_loss": regression_loss,
            "cabinet_logits": cabinet_logits,
            "condition_logits": condition_logits,
        }
        if self.vector_readout is not None:
            result["readout_loss"] = readout_loss
        if self.uses_codebook_conditions:
            result.update(
                {
                    "index_logits": index_logits,
                    "free_index_logits": free_index_logits,
                    "teacher_indices": teacher_indices,
                    "embedding_mse": embedding_mse,
                    "embedding_cosine": embedding_cosine,
                    "free_embedding_cosine": free_embedding_cosine,
                    "oracle_embedding_cosine": oracle_embedding_cosine,
                    "oracle_readout_condition_acc": oracle_readout_condition_acc,
                }
            )
        if self.regression_head is not None:
            result.update(
                {
                    "embedding_mse": embedding_mse,
                    "embedding_cosine": embedding_cosine,
                }
            )
        return result
