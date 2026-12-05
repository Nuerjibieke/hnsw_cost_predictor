#!/usr/bin/env python3
"""Train and evaluate every strict LODO+LOMO ablation fold."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OMP_THREAD_LIMIT", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from hnsw_cost.model import joint_holdout_masks, metric
from hnsw_cost.features import RECALL_FEATURES
from hnsw_cost.predictors import CostPredictor, RecallPredictor

IDENTITY_COLUMNS = [
    "dataset",
    "model_slug",
    "query_offset",
    "hnsw_ef_construction",
    "hnsw_M",
    "ef_search",
    "distance_computations",
    "num_docs",
    "true_log_cost",
    "k",
    "recall",
]


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV file through an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write a Parquet file through an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def fold_definitions(data: pd.DataFrame) -> list[tuple[int, str, str]]:
    """Enumerate the complete dataset-by-model holdout grid."""
    datasets = sorted(data.dataset.astype(str).unique())
    models = sorted(data.model_slug.astype(str).unique())
    observed = set(
        map(tuple, data[["dataset", "model_slug"]].drop_duplicates().to_numpy())
    )
    expected = {(dataset, model) for dataset in datasets for model in models}
    if observed != expected:
        raise RuntimeError(
            "training data must contain a complete dataset-by-model grid"
        )
    return [
        (index, dataset, model)
        for index, (dataset, model) in enumerate(
            ((dataset, model) for dataset in datasets for model in models),
            start=1,
        )
    ]


def read_training_table(path: Path, plan: dict) -> pd.DataFrame:
    """Read the identity and feature columns required by the plan."""
    features = list(
        dict.fromkeys(
            feature for variant in plan["variants"] for feature in variant["features"]
        )
    )
    data = pd.read_parquet(
        path, columns=list(dict.fromkeys([*IDENTITY_COLUMNS, *features]))
    )
    if not np.isfinite(
        data[["distance_computations", "num_docs", "true_log_cost"]].to_numpy(float)
    ).all():
        raise RuntimeError("training labels contain non-finite values")
    if np.isinf(data[features].to_numpy(float)).any():
        raise RuntimeError("training features contain infinite values")
    return data


def run_worker(args: argparse.Namespace, plan: dict) -> None:
    """Run the holdout folds assigned to one worker."""
    data = read_training_table(args.training_table, plan)
    folds = [
        fold
        for fold in fold_definitions(data)
        if (fold[0] - 1) % args.num_workers == args.worker_id
    ]
    for fold_index, held_dataset, held_model in folds:
        train_mask, test_mask = joint_holdout_masks(
            data.dataset,
            data.model_slug,
            held_dataset,
            held_model,
        )
        train_index = np.flatnonzero(train_mask)
        test_index = np.flatnonzero(test_mask)
        if not len(train_index) or not len(test_index):
            raise RuntimeError(f"empty holdout fold {fold_index}")
        for specification in plan["variants"]:
            variant = str(specification["name"])
            token = (
                f"fold={fold_index:02d}__dataset={held_dataset.replace('/', '__')}"
                f"__model={held_model.replace('/', '__')}"
            )
            base = args.output_root / variant
            metric_path = base / "fold_metrics" / f"{token}.csv"
            prediction_path = base / "fold_predictions" / f"{token}.parquet"
            features = specification["features"]
            train, test = data.iloc[train_index], data.iloc[test_index]
            cost_train = train.loc[train.k == 10]
            cost_model = CostPredictor(features).fit(
                cost_train, fold_index=fold_index,
                epochs=args.epochs, batch_size=args.batch_size,
                seed_base=int(plan["random_seed_base"]), threads=args.threads,
            )
            recall_features = [name for name in RECALL_FEATURES if name in features or name == "k"]
            recall_model = RecallPredictor(recall_features).fit(
                train, fold_index=fold_index, trees=args.trees, threads=args.threads)
            pred_log = cost_model.predict_log(test)
            pred_recall = recall_model.predict(test)
            if pred_log.shape != (len(test),) or not np.isfinite(pred_log).all():
                raise RuntimeError(f"invalid predictions for fold {fold_index}")
            model_root = base / "models" / f"fold{fold_index:02d}"
            cost_model.save(model_root / "cost")
            recall_model.save(model_root / "recall")
            predictions = test[IDENTITY_COLUMNS].copy()
            predictions["fold_index"] = fold_index
            predictions["pred_log_cost"] = pred_log
            predictions["pred_cost"] = np.maximum(np.expm1(pred_log), 1.0)
            predictions["pred_recall"] = pred_recall
            depths = []
            for k, group in predictions.groupby("k", observed=True):
                depths.append(dict(k=int(k), **metric(group.true_log_cost, group.pred_log_cost),
                    recall_mae_pp=float(np.mean(np.abs(group.recall - group.pred_recall)) * 100)))
            depth_metrics = pd.DataFrame(depths)
            result = dict(variant=variant, fold_index=fold_index, held_dataset=held_dataset,
                          held_model=held_model, n_rows=len(test),
                          **depth_metrics.drop(columns=["k", "n_rows"]).mean().to_dict())
            atomic_csv(depth_metrics, base / "depth_metrics" / f"{token}.csv")
            atomic_csv(pd.DataFrame([result]), metric_path)
            atomic_parquet(predictions, prediction_path)
        print(f"[ok] fold {fold_index}: {held_dataset}/{held_model}", flush=True)


def merge_variant(
    root: Path, specification: dict, expected_folds: int, expected_rows: int
) -> None:
    """Merge the fold metrics and predictions for one feature variant."""
    base = root / specification["name"]
    metric_paths = sorted((base / "fold_metrics").glob("*.csv"))
    prediction_paths = sorted((base / "fold_predictions").glob("*.parquet"))
    if len(metric_paths) != expected_folds or len(prediction_paths) != expected_folds:
        raise RuntimeError(f"incomplete fold outputs for {specification['name']}")
    metrics = pd.concat([pd.read_csv(path) for path in metric_paths], ignore_index=True)
    predictions = pd.concat(
        [pd.read_parquet(path) for path in prediction_paths], ignore_index=True
    )
    if len(predictions) != expected_rows:
        raise RuntimeError(f"prediction row mismatch for {specification['name']}")
    atomic_csv(metrics.sort_values("fold_index"), base / "fold_metrics.csv")
    atomic_parquet(predictions, base / "predictions.parquet")


def run_merge(args: argparse.Namespace, plan: dict) -> None:
    """Validate and merge every completed feature variant."""
    data = pd.read_parquet(args.training_table, columns=["dataset", "model_slug"])
    expected_folds = len(fold_definitions(data))
    for specification in plan["variants"]:
        merge_variant(args.output_root, specification, expected_folds, len(data))
    print(f"Merged {len(plan['variants'])} variants across {expected_folds} folds.")


def main() -> None:
    """Run worker or merge mode from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["worker", "merge"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--training-table", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--trees", type=int, default=420)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.num_workers <= 0 or not 0 <= args.worker_id < args.num_workers:
        raise SystemExit("invalid worker assignment")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.mode == "worker":
        run_worker(args, plan)
    else:
        run_merge(args, plan)


if __name__ == "__main__":
    main()
