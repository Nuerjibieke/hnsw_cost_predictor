# Paper results

- `prediction/`: cost metrics, recall MAE by retrieval depth, and Kendall's tau.
- `ablation/`: each geometric feature added to Context only and Full GeoCost.
- `efficiency/`: running times and speedups for the three datasets in Figure 3.
- `model_selection/`: configuration and embedding-model selection under recall targets.
- `other_indexes/`: NSG and Vamana results.

Prediction and ablation use 91 joint dataset/model holdouts. Overall metrics
average the six retrieval depths within each fold, then report the mean and
sample standard deviation across folds. Accuracy is in percent and recall MAE
is in percentage points. Other-index results use the 77 folds excluding Quora
and HotpotQA.

Timing is in seconds and includes feature extraction and prediction. The single
configuration is M=32, efConstruction=160, efSearch=128, k=10; the full grid has
five builds and 105 valid search/depth settings. Direct evaluation uses 16 CPU
cores; accelerated extraction additionally uses two A100 GPUs. Each timing uses
one deployment measurement, with shared preparation counted once and measured
components summed across configurations.

These are the final paper results. The compact example does not reproduce them;
`run_pipeline.py` evaluates the supplied vectors and writes its own output tables.
