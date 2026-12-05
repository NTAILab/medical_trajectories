from medical_transformer.quantization.base import VectorQuantizer
from medical_transformer.quantization.config import QuantizerConfig, QuantizerKind
from medical_transformer.quantization.metrics_q import (
    codebook_perplexity,
    codebook_usage,
    cosine_similarity,
    dead_code_fraction,
    index_counts,
    reconstruction_mse,
)
from medical_transformer.quantization.oracle import evaluate_quantization_oracle
from medical_transformer.quantization.phase_a import (
    collect_condition_embeddings,
    evaluate_phase_a,
    initialize_pq_kmeans,
    initialize_quantizer_kmeans,
    initialize_rvq_kmeans,
    load_quantizer,
    save_quantizer,
    sweep_pq_rate_distortion,
    train_phase_a,
)
from medical_transformer.quantization.fsq import FiniteScalarQuantizer
from medical_transformer.quantization.pq import ProductQuantizer
from medical_transformer.quantization.rvq import ResidualVectorQuantizer
from medical_transformer.quantization.reachability import (
    enumerate_decode_lattice,
    enumerate_joint_condition_ids,
    evaluate_discrete_state_coverage,
)

__all__ = [
    "FiniteScalarQuantizer",
    "ProductQuantizer",
    "QuantizerConfig",
    "QuantizerKind",
    "ResidualVectorQuantizer",
    "VectorQuantizer",
    "codebook_perplexity",
    "codebook_usage",
    "collect_condition_embeddings",
    "cosine_similarity",
    "dead_code_fraction",
    "evaluate_phase_a",
    "enumerate_decode_lattice",
    "enumerate_joint_condition_ids",
    "evaluate_discrete_state_coverage",
    "evaluate_quantization_oracle",
    "index_counts",
    "initialize_pq_kmeans",
    "initialize_quantizer_kmeans",
    "initialize_rvq_kmeans",
    "load_quantizer",
    "reconstruction_mse",
    "save_quantizer",
    "sweep_pq_rate_distortion",
    "train_phase_a",
]
