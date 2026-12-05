#!/usr/bin/env python3
"""Predict cost and recall from a feature table and candidate configurations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hnsw_cost.predictors import CostPredictor, RecallPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--configurations", type=Path, required=True,
                        help="CSV with hnsw_M,hnsw_ef_construction,ef_search,num_docs,k")
    parser.add_argument("--models", type=Path, required=True, help="directory containing cost/ and recall/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    geometry = pd.read_parquet(args.features)
    context = pd.read_csv(args.configurations)
    required = ["hnsw_M", "hnsw_ef_construction", "ef_search", "num_docs", "k"]
    if set(required) - set(context) or not np.isfinite(context[required]).all().all():
        raise ValueError("missing or invalid configuration columns")
    if (context[required] <= 0).any().any() or (context.ef_search < context.k).any() or (context.k > context.num_docs).any():
        raise ValueError("configurations require positive values and k <= min(efSearch,N)")
    inputs = context.merge(geometry, how="cross")
    out = inputs[["query_offset", *required]].copy()
    out["pred_cost"] = CostPredictor.load(args.models / "cost").predict(inputs)
    out["pred_recall"] = RecallPredictor.load(args.models / "recall").predict(inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Predicted {len(out)} query/configuration pairs.")


if __name__ == "__main__":
    main()
