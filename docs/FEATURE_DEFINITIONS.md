# Model inputs

GeoCost uses 13 geometric descriptors and four context inputs.
The cost input has 17 columns. Recall adds retrieval depth `k`, giving 18.
Embeddings are L2-normalized; cosine distance is `d(q,x)=1-q·x`.
Distance statistics use a lower bound of `1e-8` for numerical stability.
Exact distance ties are resolved by corpus row order.

## Context

`hnsw_ef_construction`, `hnsw_M`, `ef_search`, and `num_docs` denote
efConstruction, M, efSearch, and corpus size. The experiment grid includes
five construction settings, six search settings, and six retrieval depths.
Only settings with efSearch at least k are evaluated.

## Geometry

| Paper feature | Code columns | Calculation |
|---|---|---|
| LID | `adapt_lid_p005,p01,p02,p05` (each with the `adapt_lid_` prefix) | At rank K = min(N, max(20, ceil(pN))), use (K-1) divided by the sum of log(d_K/d_j) over j < K. |
| LID summary | `adapt_lid_profile_mean`, `adapt_lid_profile_max` | Mean and maximum over p = 0.001, 0.002, 0.005, 0.01, 0.02, 0.05. |
| Relative Contrast | `rc10` | Mean distance to the corpus divided by the tenth-nearest distance. |
| Separation Score | `dsp10` | Mean top-10 distance, times the sum of inverse background distances, divided by N. |
| Entropy Effective Rank | `qdir_erank_k10,k20,k40` (each with the `qdir_erank_` prefix) | Exponential spectral entropy of the Gram matrix of normalized query-to-neighbor directions. |
| Neighborhood Pruning | `full_neighborhood_pruning_mean`, `full_neighborhood_pruning_mean40` | Mean retained count around the query's nearest 10 or 40 corpus vectors. |

Pruning takes each center's nearest 160 corpus vectors, excluding itself.
Candidates are processed in increasing distance order. A candidate is discarded
when it is strictly closer to an already retained neighbor than to the center.
At most 64 neighbors are retained. Counts are cached for shared centers.
Feature extraction requires at least 161 corpus vectors.

The column name `dsp10` denotes Separation Score. It is retained to match the
stored experimental feature tables. Input order is defined by `COST_FEATURES`
and `RECALL_FEATURES` in `src/hnsw_cost/features.py`.

## Predictors

The cost model uses training-only median imputation, natural logarithms for
context inputs, signed log1p for geometry, and training-only standardization.
Each MLP has hidden layers of 64 and 64 ReLU units. Training uses weighted
absolute error in log1p distance count, AdamW, 80 epochs, batch size 8192,
learning rate 0.001 decaying to 0.0001, and weight decay 0.0001.
Each embedding model has equal total training weight. Three seeds are averaged
in log space before conversion to a distance count of at least one.

The recall model uses raw inputs and 420 LightGBM trees with 63 leaves,
learning rate 0.035, minimum leaf size 80, and L1 loss. Each training
dataset/model/depth group has equal weight. Predictions are clipped to [0,1].

## Accelerated extraction

Scanned partitions contribute their original FP32 distances. The remaining
corpus is sampled uniformly with replacement. For scanned set V, the sample
count is ceil(((N-|V|)/N)^2 log(2/delta)/(2 epsilon^2)), with epsilon = 0.01
and delta = 0.05. Each sample receives weight (N-|V|)/sample_count.
Only sampled background inner products use INT8; local directions and pruning
use the original vectors. LID and Separation Score use the combined weighted
distance statistics. Relative Contrast uses the corpus mean vector.

A partition-plan JSON contains `num_docs`, `dimension`, `nlist`, `nprobe`,
`kmeans_iterations`, and `training_rows`. These are returned by
`select_partitions(N, dimension)`. The same cached geometry can be reused
across candidate HNSW configurations.
