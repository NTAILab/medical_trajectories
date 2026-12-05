# medical_trajectories

Transformer model for synthetic patient trajectories: alternating patient condition states and cabinet visits.

The model sees `c0, a0, c1, a1, …` and learns to predict the next cabinet from each condition and the next condition from each cabinet. Trajectories are generated in code. This repository does not contain EHR extracts or patient records.

## Layout

| Path | What it is |
|------|------------|
| [`structures/`](structures/) | Domain types: cabinets, conditions, `MedicalSequence`, `TokenIdLayout` |
| [`dataset/`](dataset/) | Synthetic generators, the patient–cabinet relation, and the PyTorch `Dataset` |
| [`encoders/`](encoders/) | Condition and cabinet token encoders |
| [`decoders/`](decoders/) | Heads for the next cabinet and the next condition |
| [`medical_transformer/`](medical_transformer/) | Model wrapper, both backbones, training, Optuna benchmark, quantization, metrics |
| [`utils/`](utils/) | Device selection, sequence statistics, trajectory plots |
| [`run_benchmark.py`](run_benchmark.py) | Codebook benchmark (smoke, diagnostic, confirmatory) |
| [`run_generator_comparison.py`](run_generator_comparison.py) | Markov, interaction, and latent generators against Bayes ceilings |
| [`tests/`](tests/) | Pytest suite for the library |

`TrainConfig.architecture` selects the backbone:

| Value | Model |
|-------|--------|
| `interleaved` | One causal stream |
| `dual_cross` | Separate condition and cabinet streams with cross-attention |
| `dual_cross_pq` | `dual_cross` plus product quantization |
| `dual_cross_rvq` | `dual_cross` plus residual vector quantization |
| `dual_cross_fsq` | `dual_cross` plus finite scalar quantization |
| `dual_cross_regression` | `dual_cross` plus a linear condition head |

## Setup

Python 3.12. From the repository root:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # pytest, coverage, black
export PYTHONPATH=.
```

On PowerShell, set the path with `$env:PYTHONPATH = "."`.

Imports are rooted at the repository, not installed as a package. `PYTHONPATH` has to point at this directory. The Docker image sets it to `/workspace`.

Cached datasets land in `artifacts/`. Benchmark and training outputs land in `results_artifacts/`. Both directories are gitignored.

## Train one model

This is a short run, not the benchmark protocol. It writes a cached dataset under `artifacts/dataset/`.

```python
from medical_transformer.artifacts import (
    DatasetGenerationConfig,
    load_or_generate_dataset,
)
from medical_transformer.train import (
    TrainConfig,
    build_model,
    make_data_bundle,
    prepare_data_split,
    train_model,
)
from utils.gpu_check import get_device

device, _cuda = get_device()
dataset = load_or_generate_dataset(
    DatasetGenerationConfig(rng_seed=0, n_sequences=256, max_steps=50)
)
split = prepare_data_split(dataset, val_ratio=0.2, seed=0)
config = TrainConfig(architecture="dual_cross", num_epochs=2)
model = build_model(config, split, device)
history = train_model(
    model,
    make_data_bundle(split, batch_size=config.batch_size),
    config,
    device,
)
```

`architecture="interleaved"` trains the single-stream model instead.

## Codebook benchmark

`run_benchmark.py` trains `dual_cross` and the selected vector variants with disjoint hyperparameter-search and final cross-validation pools. The seed is 0 for both the generator and the split (`val_ratio=0.2`).

| Mode | Sequences | Search | Final train | Folds | Default models |
|------|-----------|--------|-------------|-------|----------------|
| `smoke` | 64, 8 steps | 1 trial, 1 epoch | 1 epoch | 2 | `dual_cross` plus RVQ, PQ, FSQ, regression |
| `diagnostic` | 5000, 50 steps | 5 trials, 3 epochs | 5 epochs | 3 | same as smoke |
| `confirmatory` | 20000, 50 steps | 20 trials, 5 epochs | 10 epochs | 5 | `dual_cross` and PQ |

`smoke` always retrains. `diagnostic` is the default when `--mode` is omitted. `confirmatory` uses the cache prefix `pq_focused_bench`, so a second confirmatory run reuses a finished `dual_cross` (and `dual_cross_pq` when PQ is in the list).

```bash
python run_benchmark.py --mode smoke
python run_benchmark.py --mode diagnostic
python run_benchmark.py --mode confirmatory --candidates pq
python run_benchmark.py --mode confirmatory --candidates pq rvq fsq regression
```

`--candidates` accepts `pq`, `rvq`, `fsq`, and `regression`. Passing it replaces the default model list for that mode. `dual_cross` is always included.

Each run writes a directory under `results_artifacts/benchmarks/`:

- `leaderboard.csv` — one row per finished architecture
- `failure_modes.json` — when `dual_cross` finished
- `decision_gate.json` — confirmatory mode with one finished codebook candidate
- `decision_gate_<architecture>.json` — confirmatory mode with more than one finished codebook candidate

Regression has no codebook gate file. The objective is `val_cabinet_rollout_acc`.

## Generator comparison

A separate experiment. It trains a fixed configuration (no Optuna) on the Markov, interaction, and latent generators and reports validation accuracy and NLL next to each generator's Bayes ceiling, plus a rollout check and a Shapley alignment. The default architecture is `interleaved`, the default seed is 0, and the default size is 20000 sequences of at most 50 steps for 10 epochs.

```bash
python run_generator_comparison.py
python run_generator_comparison.py --kinds latent --epochs 20
python run_generator_comparison.py --seeds 0 1 2 --architectures interleaved dual_cross
```

Tables and per-run JSON are written to `results_artifacts/generator_comparison/` (`runs.csv`, `summary.csv`). `--out` changes that directory.

## Docker

The image is `python:3.12-slim` plus the pinned CUDA build of `torch==2.10.0`. The host needs an NVIDIA driver and the NVIDIA Container Toolkit. On Windows that is Docker Desktop with the WSL 2 backend.

```bash
docker compose build
docker compose run --rm experiments python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
docker compose up
```

`docker compose up` runs `python run_benchmark.py --mode smoke`. A confirmatory run is explicit:

```bash
docker compose run --rm experiments python run_benchmark.py --mode confirmatory --candidates pq
docker compose run --rm experiments python run_generator_comparison.py
docker compose run --rm experiments python -m pytest -q --cov
```

The repository is bind-mounted at `/workspace`, so `artifacts/` and `results_artifacts/` are written on the host.

## Tests

```bash
python -m pytest -q --cov
```

Coverage is configured in `pyproject.toml` (branch coverage, 91% minimum on the six packages). Black uses 88-character lines and Python 3.12:

```bash
black --check .
```
