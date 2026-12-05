"""Train, save and apply the final GeoCost cost and recall predictors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CONTEXT_FEATURES, COST_FEATURES, RECALL_FEATURES
from .model import build_lgbm

# The final experiments retained these seeded weights when reducing the input
# basis. Removed descriptors are not computed or passed to either predictor.
_INITIAL_COLUMNS = CONTEXT_FEATURES[:3] + [
    "lid20", "adapt_lid_p005", "adapt_lid_p01", "adapt_lid_p02", "adapt_lid_p05",
    "adapt_lid_profile_mean", "adapt_lid_profile_max", "adapt_lid_profile_slope",
    "adapt_local_expansion_ratio_2r_p002", "adapt_local_expansion_ratio_2r_p01",
    "adapt_local_expansion_profile_mean", "rc10", "dsp10", "qdir_erank_k10",
    "qdir_erank_k20", "qdir_erank_k40", "num_docs",
]


def equal_group_weights(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Give each observed group equal total weight, with mean row weight one."""
    if frame.empty or frame[columns].isna().any().any():
        raise ValueError("weight groups must be nonempty and fully specified")
    counts = frame.groupby(columns, observed=True, dropna=False)[columns[0]].transform("size")
    groups = len(frame[columns].drop_duplicates())
    return len(frame) / (groups * counts.to_numpy(np.float64))


def _network(width: int):
    from torch import nn
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def _initialized_network(features: list[str]):
    import torch
    base = _network(len(_INITIAL_COLUMNS))
    network = _network(len(features))
    with torch.no_grad():
        network[0].weight.zero_()
        for column, name in enumerate(features):
            if name in _INITIAL_COLUMNS:
                network[0].weight[:, column].copy_(base[0].weight[:, _INITIAL_COLUMNS.index(name)])
        network[0].bias.copy_(base[0].bias)
        for layer in (2, 4):
            network[layer].load_state_dict(base[layer].state_dict())
    return network


class CostPredictor:
    """Three 64-by-64 ReLU MLPs, averaged in log1p distance-count space."""

    def __init__(self, features=None):
        self.features = list(COST_FEATURES if features is None else features)
        if not self.features or not set(self.features) <= set(COST_FEATURES):
            raise ValueError("unknown cost inputs")
        self.networks = []

    def _transform(self, frame, fit=False):
        values = frame[self.features]
        if fit:
            self.medians = values.median().fillna(0.0).to_dict()
        x = values.fillna(pd.Series(self.medians)).to_numpy(np.float64, copy=True)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite model inputs")
        context = [i for i, name in enumerate(self.features) if name in CONTEXT_FEATURES]
        geometry = [i for i in range(len(self.features)) if i not in context]
        if np.any(x[:, context] <= 0):
            raise ValueError("context inputs must be positive")
        x[:, context] = np.log(x[:, context])
        x[:, geometry] = np.sign(x[:, geometry]) * np.log1p(np.abs(x[:, geometry]))
        if fit:
            self.mean, self.std = x.mean(0), x.std(0)
            self.std[self.std < 1e-8] = 1.0
        return np.ascontiguousarray((x - self.mean) / self.std, dtype=np.float32)

    def fit(self, frame, fold_index=1, epochs=80, batch_size=8192,
            seed_base=20260618, seed_offsets=(0, 1000, 2000), threads=4):
        import torch
        if epochs <= 0 or batch_size <= 0 or threads <= 0 or not seed_offsets:
            raise ValueError("invalid training settings")
        if "k" in frame and not (frame.k == 10).all():
            raise ValueError("the cost predictor is trained only on k=10 labels")
        torch.set_num_threads(threads)
        x = torch.from_numpy(self._transform(frame, fit=True))
        y = torch.from_numpy(frame.true_log_cost.to_numpy(np.float32))
        if not torch.isfinite(y).all():
            raise ValueError("nonfinite cost targets")
        weights = torch.from_numpy(equal_group_weights(frame, ["model_slug"]).astype(np.float32))
        self.networks = []
        self.seeds = [int(seed_base + fold_index + offset) for offset in seed_offsets]
        for seed in self.seeds:
            torch.manual_seed(seed)
            net = _initialized_network(self.features)
            with torch.no_grad():
                net[-1].bias.fill_(float((y * weights).sum() / weights.sum()))
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
            generator = torch.Generator().manual_seed(seed + 1)
            for _ in range(epochs):
                net.train()
                for indices in torch.randperm(len(x), generator=generator).split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    loss = ((net(x[indices]).squeeze(-1) - y[indices]).abs() * weights[indices]).mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("nonfinite training loss")
                    loss.backward()
                    optimizer.step()
                scheduler.step()
            self.networks.append(net.eval())
        return self

    def predict_log(self, frame):
        import torch
        if not self.networks:
            raise RuntimeError("fit or load the cost predictor first")
        x = self._transform(frame)
        if len(x) == 0:
            return np.empty(0, dtype=float)
        predictions = []
        with torch.inference_mode():
            for net in self.networks:
                parts = [net(torch.from_numpy(x[start:start + 16384])).squeeze(-1).numpy()
                         for start in range(0, len(x), 16384)]
                predictions.append(np.concatenate(parts).astype(float))
        return np.mean(predictions, axis=0)

    def predict(self, frame):
        return np.maximum(np.expm1(self.predict_log(frame)), 1.0)

    def save(self, folder):
        import torch
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save([net.state_dict() for net in self.networks], folder / "weights.pt")
        (folder / "model.json").write_text(json.dumps(dict(
            features=self.features, medians=self.medians, mean=self.mean.tolist(),
            std=self.std.tolist(), seeds=self.seeds), indent=2) + "\n")

    @classmethod
    def load(cls, folder):
        import torch
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text())
        model = cls(meta["features"])
        model.medians = meta["medians"]
        model.mean, model.std = np.asarray(meta["mean"]), np.asarray(meta["std"])
        model.seeds = meta["seeds"]
        for state in torch.load(folder / "weights.pt", map_location="cpu", weights_only=True):
            net = _network(len(model.features))
            net.load_state_dict(state)
            model.networks.append(net.eval())
        return model


class RecallPredictor:
    """LightGBM with the same geometry/context and the requested retrieval depth."""

    def __init__(self, features=None):
        self.features = list(RECALL_FEATURES if features is None else features)
        if "k" not in self.features or not set(self.features) <= set(RECALL_FEATURES):
            raise ValueError("recall inputs must include k and use the GeoCost basis")

    def _transform(self, frame):
        x = frame[self.features].fillna(pd.Series(self.medians)).to_numpy(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite recall inputs")
        return x

    def fit(self, frame, fold_index=1, trees=420, threads=4):
        if frame.empty or (frame.ef_search < frame.k).any():
            raise ValueError("recall training requires nonempty rows with efSearch >= k")
        y = frame.recall.to_numpy(float)
        if not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
            raise ValueError("recall targets must lie in [0, 1]")
        self.medians = frame[self.features].median().fillna(0.0).to_dict()
        weights = equal_group_weights(frame, ["dataset", "model_slug", "k"])
        regressor = build_lgbm(fold_index, len(self.features), 20360618)
        regressor.set_params(n_estimators=trees, n_jobs=threads)
        regressor.fit(self._transform(frame), y, sample_weight=weights)
        self.booster = regressor.booster_
        return self

    def predict(self, frame):
        return np.clip(self.booster.predict(self._transform(frame), num_threads=1), 0.0, 1.0)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / "trees.txt"))
        (folder / "model.json").write_text(json.dumps(
            dict(features=self.features, medians=self.medians), indent=2) + "\n")

    @classmethod
    def load(cls, folder):
        import lightgbm as lgb
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text())
        model = cls(meta["features"])
        model.medians = meta["medians"]
        model.booster = lgb.Booster(model_file=str(folder / "trees.txt"))
        return model
