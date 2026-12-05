# GeoCost

GeoCost predicts each query's HNSW distance computation count and recall from
embeddings and candidate index parameters. It uses 13 geometric features and
four context inputs. Cost prediction averages three MLPs; recall prediction
uses LightGBM with retrieval depth as an additional input.

## Theoretical proofs

The complete proofs for Section IV-D of **Geometry-Aware HNSW Search Cost
Prediction** are available in the [supplementary PDF](supplementary/theoretical_proofs.pdf).
[Source and build instructions](supplementary/README.md) are included.

## Install and run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python run_pipeline.py --epochs 2 --trees 8
```

This compact example checks the complete workflow on the included vectors.
The two-epoch/eight-tree settings are for a quick code check. Omit those flags
to use 80 epochs and 420 trees. Outputs are written to `artifacts/example/` and
`artifacts/example/results/`. Existing outputs require `--overwrite` or new output paths.
These example outputs are not the paper's experimental results.

## Core code

- [Feature extraction](src/hnsw_cost/features.py): LID, Relative Contrast,
  Separation Score, Entropy Effective Rank, and Neighborhood Pruning.
- [Predictors](src/hnsw_cost/predictors.py): training, preprocessing, model
  persistence, and inference for both cost and recall.
- [Accelerated extraction](src/hnsw_cost/accelerated.py): partition scans,
  DKWM background sampling, INT8 distance estimates, and cached pruning.
- [Label collection](pipeline/02_measure_query_costs/measure_query_costs.py):
  per-query FAISS distance counts and recall against exact neighbors.
- [Evaluation](pipeline/05_train_and_evaluate/run_joint_holdout.py):
  joint dataset/model holdout and feature ablation.
- [Downstream selection](experiments/model_selection.py): configuration or
  embedding-model selection under a mean recall target.

The final settings are in `configs/hnsw_grid.json` and
`configs/ablation_plan.json`. Feature formulas and input names are in
[FEATURE_DEFINITIONS.md](docs/FEATURE_DEFINITIONS.md).

## Run with exported vectors

Follow [vectors/README.md](vectors/README.md) to prepare the embeddings and lock.
Then run:

```bash
python run_pipeline.py --vector-root /path/to/vectors \
  --lock /path/to/vector_lock.json \
  --output-root artifacts/run --results-root artifacts/run/results
```

Use `--prepare-only` to stop after label and feature collection. Training requires
multiple datasets and embedding models. Every test fold excludes both the test
dataset and the test model from training, including preprocessing. Cost training
uses only depth 10; its predictions are reused at other depths. Recall training
gives each dataset/model/depth group equal total weight. Metrics are averaged
over depths within each fold, then over folds.

## Predict without an HNSW index

Extract a feature table with `pipeline/03_extract_query_features/compute_query_features.py`.
Create a configuration CSV with columns
`hnsw_M,hnsw_ef_construction,ef_search,num_docs,k`. Apply a saved model pair:

```bash
python predict.py --features query_features.parquet \
  --configurations configurations.csv \
  --models artifacts/example/joint_holdout/geocost/models/fold01 \
  --output predictions.csv
```

The model directory contains `cost/` and `recall/`. Extraction needs embeddings;
prediction reuses the features across all configurations.

## Accelerated features

Pass `--mode accelerated` to the feature-extraction script. ScaNN's autopilot
chooses the partition counts from corpus size and dimension. Alternatively,
supply its saved metadata with `--partition-plan plan.json`.
The CPU path uses FAISS clustering. On Linux, `--device cuda:0,cuda:1` uses
CuPy and cuVS for partition preparation and scans across the specified GPUs.
ScaNN and the CUDA packages are optional and must be installed in compatible
environments. This portable runner omits cluster-specific scheduling.

For the native INT8 kernel, compile once and pass `--int8-library`:

```bash
mkdir -p artifacts
c++ -O3 -fno-fast-math -std=c++17 -march=native -shared -fPIC \
  src/hnsw_cost/int8_scores.cpp -o artifacts/int8_scores.so
```

The kernel uses AVX512 VNNI when available, with a scalar fallback.
The default NumPy backend uses the same quantization and integer arithmetic.
Runtime depends on the backend and hardware.

## Checks

```bash
python -m unittest discover -s tests -v
```

Reported experimental tables are in [results/](results/). The adapted PGTuner
baseline is in [baseline/](baseline/).
