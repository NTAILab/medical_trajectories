"""Train models on the Markov, interaction and latent generators.

For each (seed, generator, architecture) the script reports validation
accuracy and NLL beside the Bayes ceilings of that generator, the
last-visit ceiling, a one-shot rollout evaluation against two generator
references, and the Shapley alignment of the model with the generator.

    python run_generator_comparison.py
    python run_generator_comparison.py --kinds latent --epochs 20
    python run_generator_comparison.py --seeds 0 1 2 --architectures interleaved dual_cross
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dataset.relation_diagnostics import (
    MonteCarloOracleReport,
    RolloutReferenceReport,
    compute_first_order_oracle_metrics,
    estimate_oracle_metrics,
    estimate_rollout_references,
    gap_closed,
    mode_flip_mass,
)
from medical_transformer.artifacts import (
    DatasetGenerationConfig,
    load_or_generate_dataset,
    make_trajectory_generator,
)
from medical_transformer.shapley import (
    explain_cabinet,
    explain_next_condition,
    next_condition_logits,
)
from medical_transformer.train import (
    TrainConfig,
    build_model,
    create_training_state,
    evaluate,
    make_data_bundle,
    move_batch_to_device,
    prepare_data_split,
    train_model,
)
from utils.gpu_check import get_device

KINDS = ("markov", "interaction", "latent", "greedy")
ARCHITECTURES = (
    "interleaved",
    "dual_cross",
    "dual_cross_rvq",
    "dual_cross_pq",
    "dual_cross_fsq",
    "dual_cross_regression",
)
VECTOR_ARCHITECTURES = frozenset(
    {
        "dual_cross_rvq",
        "dual_cross_pq",
        "dual_cross_fsq",
        "dual_cross_regression",
    }
)
FIRST_ORDER = ("markov", "interaction")
_SKIP_TABLE_KEYS = ("epoch_records", "mode_flip_prev_values")
_JOINT_ORACLE_LIMIT = 100_000
_ROLLOUT_KEYS = (
    "val_cabinet_rollout_acc",
    "val_cabinet_rollout_levenshtein",
    "val_cabinet_rollout_levenshtein_norm",
    "val_cabinet_rollout_kl",
    "val_cabinet_rollout_js",
    "val_cabinet_oracle_index_rollout_acc",
    "val_oracle_index_rollout_embedding_cosine",
)


def _dataset_cache_dir(kind: str, seed: int, condition_specs: list[int] | None) -> Path:
    cache_dir = Path("artifacts") / "generators" / kind
    if condition_specs is not None:
        cache_dir = cache_dir / ("spec-" + "-".join(str(n) for n in condition_specs))
    return cache_dir / f"seed{seed}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=KINDS,
        default=["markov", "interaction", "latent"],
    )
    parser.add_argument(
        "--greedy-base",
        choices=("markov", "interaction", "latent"),
        default="markov",
    )
    parser.add_argument(
        "--condition-specs",
        nargs="+",
        type=int,
        default=None,
        help="States per feature. Default keeps the cached [3, 2, 4] schema.",
    )
    parser.add_argument("--n-sequences", type=int, default=20_000)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--architectures",
        nargs="+",
        choices=ARCHITECTURES,
        default=["interleaved"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--mc-sequences", type=int, default=4000)
    parser.add_argument("--rollout-mc-sequences", type=int, default=20_000)
    parser.add_argument("--shapley-samples", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, default=Path("results_artifacts") / "generator_comparison"
    )
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = [args.seed]
    return args


def _run_stem(kind: str, architecture: str, seed: int) -> str:
    return f"{kind}__{architecture}__seed{seed}"


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _raw_trajectory(
    item: dict[str, Any], layout: Any, n_features: int
) -> tuple[list[list[int]], list[int]]:
    cond_mask = item["condition_mask"].bool()
    cab_mask = item["cabinet_mask"].bool()
    conditions = [
        [
            layout.decode_condition_feature(i, int(item["conditions"][t, i]))
            for i in range(n_features)
        ]
        for t in range(item["conditions"].size(0))
        if bool(cond_mask[t])
    ]
    cabinets = [
        layout.cabinet_local_id(int(item["cabinets"][t])) - 1
        for t in range(item["cabinets"].size(0))
        if bool(cab_mask[t])
    ]
    return conditions, cabinets


def _shapley_alignment(
    model: torch.nn.Module,
    generator: Any,
    val_dataset: Any,
    pad_cabinet_id: int,
    n_features: int,
    n_samples: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    alignments: dict[str, list[float]] = {"cabinet": []}
    alignments.update({f"cond_{i}": [] for i in range(n_features)})
    order = rng.permutation(len(val_dataset))
    taken = 0
    for index in order:
        if taken >= n_samples:
            break
        item = val_dataset[int(index)]
        valid = (item["cabinets"] != pad_cabinet_id).nonzero(as_tuple=False).flatten()
        if len(valid) == 0:
            continue
        step = int(valid[rng.integers(len(valid))])
        explanation = explain_cabinet(
            model, generator, item["conditions"], item["cabinets"], step
        )
        alignments["cabinet"].append(explanation.alignment())
        for i in range(n_features):
            explanation = explain_next_condition(
                model, generator, item["conditions"], item["cabinets"], step, i
            )
            alignments[f"cond_{i}"].append(explanation.alignment())
        taken += 1
    return {
        key: float(np.mean(values)) if values else float("nan")
        for key, values in alignments.items()
    }


def _vector_condition_accuracy(
    model: torch.nn.Module,
    loader: Any,
    n_features: int,
    device: torch.device,
) -> list[float]:
    correct = [0] * n_features
    total = [0] * n_features
    model.eval()
    encoders = model.token_encoders
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(
                batch["conditions"],
                batch["cabinets"],
                padding_mask=batch.get("padding_mask"),
                condition_mask=batch.get("condition_mask"),
                cabinet_mask=batch.get("cabinet_mask"),
            )
            mask = batch["condition_mask"][:, 1:].bool()
            local = encoders.global_to_local_conditions(batch["conditions"][:, 1:, :])
            for feature_idx in range(n_features):
                logits = next_condition_logits(model, outputs, feature_idx)
                hit = (logits.argmax(dim=-1) == local[:, :, feature_idx]) & mask
                correct[feature_idx] += int(hit.sum())
                total[feature_idx] += int(mask.sum())
    return [
        hits / count if count else 0.0
        for hits, count in zip(correct, total, strict=True)
    ]


def _oracle_row(
    kind: str,
    oracle: MonteCarloOracleReport,
    rollout_ref: RolloutReferenceReport,
    extra: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": kind,
        "oracle_cabinet_acc": oracle.cabinet_oracle_acc,
        "last_visit_cabinet_acc": oracle.cabinet_last_visit_acc,
        "oracle_cabinet_nll": oracle.cabinet_oracle_cross_entropy_nats,
        "last_visit_cabinet_nll": oracle.cabinet_last_visit_cross_entropy_nats,
        "oracle_condition_nll": float(
            np.mean(oracle.condition_oracle_cross_entropy_nats)
        ),
        "last_visit_condition_nll": float(
            np.mean(oracle.condition_last_visit_cross_entropy_nats)
        ),
        "rollout_greedy_acc": rollout_ref.greedy_acc,
        "rollout_open_loop_acc": rollout_ref.open_loop_acc,
        "rollout_random_acc": rollout_ref.random_acc,
        "oracle_visit_acc": oracle.visit_oracle_acc,
    }
    for i, acc in enumerate(oracle.condition_oracle_acc):
        row[f"oracle_cond_acc_{i}"] = acc
        row[f"last_visit_cond_acc_{i}"] = oracle.condition_last_visit_acc[i]
        row[f"oracle_cond_random_{i}"] = oracle.condition_random_acc[i]
    row["oracle_cabinet_random"] = oracle.cabinet_random_acc
    row.update(extra)
    return row


def _write_tables(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    slim = [
        {key: value for key, value in row.items() if key not in _SKIP_TABLE_KEYS}
        for row in rows
    ]
    runs = pd.DataFrame(slim)
    runs.to_csv(out_dir / "runs.csv", index=False)
    if runs.empty:
        return
    group_cols = [col for col in ("kind", "architecture") if col in runs.columns]
    value_cols = [
        col
        for col in runs.columns
        if col not in group_cols + ["seed"] and pd.api.types.is_numeric_dtype(runs[col])
    ]
    if not group_cols or not value_cols:
        return
    grouped = runs.groupby(group_cols, sort=True)[value_cols]
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(out_dir / "summary.csv")


def run_architecture(
    *,
    kind: str,
    architecture: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    dataset: Any,
    generator: Any,
    oracle: MonteCarloOracleReport,
    rollout_ref: RolloutReferenceReport,
    extra: dict[str, Any],
) -> dict[str, Any]:
    started = time.time()
    n_features = generator.schema.patient_condition_len()
    _set_seed(seed)
    config = TrainConfig(architecture=architecture, num_epochs=args.epochs)
    split = prepare_data_split(dataset, val_ratio=0.2, seed=seed)
    data = make_data_bundle(split, batch_size=config.batch_size)
    model = build_model(config, split, device)
    records = train_model(
        model, data, config, device, track_rollout=False, rng_seed=seed
    )
    final = records[-1]

    eval_data = make_data_bundle(split, batch_size=256)
    state = create_training_state(model, config, eval_data, device, track_rollout=True)
    evaluate(
        model,
        eval_data.val_loader,
        device,
        metrics=state.val_metrics,
        condition_pad_ids=eval_data.condition_pad_ids,
        **config.loss_kwargs(),
    )
    rollout_metrics = state.val_metrics.flatten(prefix="val_")

    row = _oracle_row(kind, oracle, rollout_ref, extra)
    row.update(
        {
            "architecture": architecture,
            "seed": seed,
            "val_cabinet_acc": final["val_cabinet_acc"],
            "gap_closed_cabinet": gap_closed(
                final["val_cabinet_acc"],
                oracle.cabinet_random_acc,
                oracle.cabinet_oracle_acc,
            ),
            "val_cabinet_nll": final["val_cabinet_loss"],
            "val_condition_nll": final["val_condition_loss"],
            "val_visit_acc": final["val_visit_acc"],
        }
    )
    for i in range(n_features):
        model_acc = final[f"val_cond_acc_{i}"]
        row[f"val_cond_acc_{i}"] = model_acc
        row[f"gap_closed_cond_{i}"] = gap_closed(
            model_acc, oracle.condition_random_acc[i], oracle.condition_oracle_acc[i]
        )

    for key, value in rollout_metrics.items():
        if key in _ROLLOUT_KEYS or key.startswith("val_cond_rollout_"):
            row[key] = value
    row["val_visit_rollout_acc"] = rollout_metrics.get("val_visit_rollout_acc")
    row["val_condition_rollout_acc"] = rollout_metrics.get("val_condition_rollout_acc")
    row["gap_closed_rollout"] = gap_closed(
        float(row["val_cabinet_rollout_acc"]),
        rollout_ref.random_acc,
        rollout_ref.open_loop_acc,
    )

    if architecture in VECTOR_ARCHITECTURES:
        vector_acc = _vector_condition_accuracy(
            model, eval_data.val_loader, n_features, device
        )
        for i, acc in enumerate(vector_acc):
            row[f"val_vector_cond_acc_{i}"] = acc
            row[f"gap_closed_vector_cond_{i}"] = gap_closed(
                acc, oracle.condition_random_acc[i], oracle.condition_oracle_acc[i]
            )

    alignment = _shapley_alignment(
        model,
        generator,
        split.val_dataset,
        split.token_layout.cabinet_pad_global_id(),
        n_features,
        args.shapley_samples,
        seed,
    )
    row.update({f"shapley_alignment_{key}": value for key, value in alignment.items()})
    row["epoch_records"] = records
    row["seconds"] = time.time() - started
    return row


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device, _ = get_device()
    out_dir = (
        args.resume
        if args.resume is not None
        else args.out / time.strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    args_payload = {
        **vars(args),
        "out": str(args.out),
        "resume": str(args.resume) if args.resume is not None else None,
        "device": str(device),
    }
    (out_dir / "args.json").write_text(json.dumps(args_payload, indent=2, default=str))

    rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        for kind in args.kinds:
            pending = [
                architecture
                for architecture in args.architectures
                if not (
                    out_dir / f"{_run_stem(kind, architecture, seed)}.json"
                ).exists()
            ]
            done_paths = [
                out_dir / f"{_run_stem(kind, architecture, seed)}.json"
                for architecture in args.architectures
                if (out_dir / f"{_run_stem(kind, architecture, seed)}.json").exists()
            ]
            for path in done_paths:
                rows.append(json.loads(path.read_text()))
            if not pending:
                continue

            dataset_config = DatasetGenerationConfig(
                rng_seed=seed,
                n_sequences=args.n_sequences,
                max_steps=args.max_steps,
                generator_kind=kind,
                generator_params=(
                    {"base_kind": args.greedy_base} if kind == "greedy" else {}
                ),
                **(
                    {"condition_specs": list(args.condition_specs)}
                    if args.condition_specs is not None
                    else {}
                ),
            )
            dataset = load_or_generate_dataset(
                dataset_config,
                cache_dir=_dataset_cache_dir(kind, seed, args.condition_specs),
            )
            generator = make_trajectory_generator(dataset_config)
            n_features = generator.schema.patient_condition_len()
            split = prepare_data_split(dataset, val_ratio=0.2, seed=seed)

            oracle = estimate_oracle_metrics(
                make_trajectory_generator(
                    replace(dataset_config, rng_seed=seed + 1000)
                ),
                n_sequences=args.mc_sequences,
                max_steps=args.max_steps,
            )
            print(f"[{kind} seed={seed}] {oracle.summary()}", flush=True)

            extra: dict[str, Any] = {}
            joint_size = 1
            for feature_idx in range(n_features):
                joint_size *= generator.schema.state_count(feature_idx)
            if kind in FIRST_ORDER and joint_size <= _JOINT_ORACLE_LIMIT:
                stationary = compute_first_order_oracle_metrics(generator)
                extra["stationary_cabinet_oracle_acc"] = stationary.cabinet_oracle_acc
                extra["mode_flip_prev_values"] = mode_flip_mass(generator)[
                    :, :n_features
                ].tolist()
            elif kind in FIRST_ORDER:
                print(
                    f"[{kind} seed={seed}] skip exact joint oracle "
                    f"({joint_size} states)",
                    flush=True,
                )

            trajectories = [
                _raw_trajectory(split.val_dataset[i], split.token_layout, n_features)
                for i in range(len(split.val_dataset))
            ]
            rollout_ref = estimate_rollout_references(
                make_trajectory_generator(
                    replace(dataset_config, rng_seed=seed + 2000)
                ),
                trajectories,
                n_sequences=args.rollout_mc_sequences,
                max_steps=args.max_steps,
            )
            print(f"[{kind} seed={seed}] {rollout_ref.summary()}", flush=True)

            for architecture in pending:
                print(
                    f"[{kind} {architecture} seed={seed}] training...",
                    flush=True,
                )
                row = run_architecture(
                    kind=kind,
                    architecture=architecture,
                    seed=seed,
                    args=args,
                    device=device,
                    dataset=dataset,
                    generator=generator,
                    oracle=oracle,
                    rollout_ref=rollout_ref,
                    extra=extra,
                )
                rows.append(row)
                path = out_dir / f"{_run_stem(kind, architecture, seed)}.json"
                path.write_text(json.dumps(row, indent=2, default=float))
                _write_tables(out_dir, rows)
                print(
                    f"[{kind} {architecture} seed={seed}] "
                    f"cab={row['val_cabinet_acc']:.4f} "
                    f"rollout={row['val_cabinet_rollout_acc']:.4f} "
                    f"in {row['seconds']:.0f}s",
                    flush=True,
                )

    _write_tables(out_dir, rows)
    table = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key not in _SKIP_TABLE_KEYS}
            for row in rows
        ]
    )
    if not table.empty:
        with pd.option_context("display.float_format", "{:.4f}".format):
            print(table.to_string(index=False))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
