#!/usr/bin/env python3
"""Choose HNSW configurations or embedding models under a mean recall target."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from hnsw_cost.predictors import CostPredictor, RecallPredictor

SETTINGS = ["hnsw_ef_construction", "hnsw_M", "ef_search"]


def decisions_from_predictions(predictions, targets, choose_model=False):
    """Score cases with a measured feasible choice; missing choices fail."""
    grouping = ["model_slug", *SETTINGS, "k"]
    means = predictions.groupby(grouping, observed=True)[
        ["distance_computations", "recall", "pred_cost", "pred_recall"]].mean().reset_index()
    rows = []
    for k, candidates in means.groupby("k", observed=True):
        for target in targets:
            feasible = candidates.loc[candidates.recall >= target]
            if feasible.empty:
                continue
            eligible = candidates.loc[candidates.pred_recall >= target]
            best = feasible.distance_computations.min()
            correct = False
            chosen_model = None
            if not eligible.empty:
                selected = eligible.sort_values(["pred_cost", "model_slug", *SETTINGS], kind="stable").iloc[0]
                chosen_model = selected.model_slug
                meets_target = selected.recall >= target
                if choose_model:
                    model_best = feasible.loc[feasible.model_slug == chosen_model, "distance_computations"]
                    correct = bool(meets_target and len(model_best) and np.isclose(model_best.min(), best, rtol=1e-12))
                else:
                    correct = bool(meets_target and np.isclose(selected.distance_computations, best, rtol=1e-12))
            rows.append(dict(k=int(k), target_recall=float(target), correct=correct,
                             recommended_model=chosen_model))
    return rows


def evaluate(data, task="model", targets=(0.7, 0.75, 0.8, 0.85, 0.9), epochs=80, trees=420):
    datasets = sorted(data.dataset.unique())
    models = sorted(data.model_slug.unique())
    width = 2 if task == "model" else 1
    if len(datasets) < 2 or len(models) <= width:
        raise ValueError("holdout training needs another dataset and another model")
    rows = []
    episode = 0
    for dataset in datasets:
        for held in itertools.combinations(models, width):
            episode += 1
            train = data.loc[(data.dataset != dataset) & ~data.model_slug.isin(held)]
            test = data.loc[(data.dataset == dataset) & data.model_slug.isin(held)]
            if train.empty or test.empty:
                raise ValueError("empty selection episode")
            cost = CostPredictor().fit(train.loc[train.k == 10], fold_index=episode, epochs=epochs)
            recall = RecallPredictor().fit(train, fold_index=episode, trees=trees)
            predictions = test.copy()
            predictions["pred_cost"] = cost.predict(test)
            predictions["pred_recall"] = recall.predict(test)
            for row in decisions_from_predictions(predictions, targets, choose_model=(task == "model")):
                rows.append(dict(dataset=dataset, held_models="|".join(held), **row))
            print(f"[ok] {dataset}: {', '.join(held)}", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-table", type=Path, required=True)
    parser.add_argument("--task", choices=["configuration", "model"], default="model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--trees", type=int, default=420)
    args = parser.parse_args()
    rows = evaluate(pd.read_parquet(args.training_table), task=args.task,
                    epochs=args.epochs, trees=args.trees)
    if rows.empty:
        raise ValueError("no cases have a feasible measured configuration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output.with_suffix(".decisions.csv"), index=False)
    result = rows.groupby(["k", "target_recall"], observed=True).correct.agg(["count", "mean"]).reset_index()
    result["accuracy_percent"] = result.pop("mean") * 100
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
