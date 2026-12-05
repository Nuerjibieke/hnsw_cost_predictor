# GeoCost

GeoCost predicts each query's HNSW distance computation count and recall from
embeddings and candidate index parameters. It combines 13 geometric features
with four context inputs, using three MLPs for cost and LightGBM for recall.

[Complete theoretical proofs](supplementary/theoretical_proofs.pdf) ·
[Proof source and build instructions](supplementary/README.md) ·
[Paper results](results/)

## Install and run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python run_pipeline.py --epochs 2 --trees 8
```

This runs the included example with reduced training. Omit `--epochs 2 --trees 8`
for the paper's 80-epoch/420-tree settings. Outputs go to `artifacts/example/`;
use `--overwrite` to replace an existing run. Example results are separate
from the paper results linked above.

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

Settings: [HNSW grid](configs/hnsw_grid.json), [ablation plan](configs/ablation_plan.json),
and [feature definitions](docs/FEATURE_DEFINITIONS.md).

## Run with exported vectors

Prepare embeddings and a manifest lock as described in [vectors/](vectors/README.md):

```bash
python run_pipeline.py --vector-root /path/to/vectors \
  --lock /path/to/vector_lock.json \
  --output-root artifacts/run --results-root artifacts/run/results
```

Use `--prepare-only` for label and feature collection. Training requires multiple
datasets and models; each fold excludes both its test dataset and test model.
Cost training uses depth 10 and reuses predictions at other depths. Recall training
weights dataset/model/depth groups equally. Metrics are averaged over depths,
then over folds.

## Predict without an HNSW index

Extract features with `pipeline/03_extract_query_features/compute_query_features.py`
and prepare a configuration CSV with columns
`hnsw_M,hnsw_ef_construction,ef_search,num_docs,k`:

```bash
python predict.py --features query_features.parquet \
  --configurations configurations.csv \
  --models artifacts/example/joint_holdout/geocost/models/fold01 \
  --output predictions.csv
```

The model directory contains `cost/` and `recall/`. Features are reused across configurations.

## Accelerated features

Pass `--mode accelerated` to feature extraction. Install ScaNN for automatic
partition settings, or supply `--partition-plan plan.json` using the
[documented fields](docs/FEATURE_DEFINITIONS.md#accelerated-extraction).
CPU clustering uses FAISS. Linux GPU execution, such as `--device cuda:0,cuda:1`,
requires CuPy and cuVS.

For the native INT8 kernel, compile once and pass `--int8-library`:

```bash
mkdir -p artifacts
c++ -O3 -fno-fast-math -std=c++17 -march=native -shared -fPIC \
  src/hnsw_cost/int8_scores.cpp -o artifacts/int8_scores.so
```

The kernel uses AVX512 VNNI when available, otherwise scalar arithmetic.
The default NumPy backend uses the same quantization and integer arithmetic.

## Checks

```bash
python -m unittest discover -s tests -v
```

The adapted PGTuner baseline is in [baseline/](baseline/).
