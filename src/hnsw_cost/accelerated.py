"""Partition scans, DKWM background sampling, and the original GeoCost features."""

from __future__ import annotations

import math
import re
import hashlib
import numpy as np
import pandas as pd

from .features import (EPS, PCTS, QUERY_FEATURES, PRUNING_FEATURES,
                       normalized_direction_effective_rank, retained_neighbor_count)
from .quantization import QuantizedCorpus


def _stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


def _message(text, name):
    match = re.search(r"(?m)^\s*" + re.escape(name) + r"\s*\{", text)
    if match is None:
        return None
    depth = 1
    for index in range(match.end(), len(text)):
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            return text[match.end():index]
    raise ValueError("unclosed ScaNN configuration")


def _integer(text, name):
    match = re.search(r"(?m)^\s*" + re.escape(name) + r"\s*:\s*(\d+)\s*$", text)
    if match is None:
        raise ValueError("missing ScaNN field: " + name)
    return int(match.group(1))


def select_partitions(n, dimension):
    """Use ScaNN's original metadata-only autopilot selection."""
    import scann
    from scann.scann_ops.py import scann_builder, scann_ops_pybind
    if n < 161 or dimension <= 0:
        raise ValueError("at least 161 corpus vectors are needed")
    builder = scann.scann_ops_pybind.builder(
        np.empty((0, dimension), np.float32), max(40, math.ceil(0.002 * n)), "dot_product").autopilot()
    request = scann_builder.ScannBuilder.create_config(builder)
    config = scann_ops_pybind.scann_pybind.ScannNumpy.suggest_autopilot(request, n, dimension)
    partition = _message(config, "partitioning")
    if partition is None:
        if _message(config, "brute_force") is None:
            raise ValueError("unsupported ScaNN configuration")
        lists, probes, iterations, rows = 1, 1, 0, 0
    else:
        lists = _integer(partition, "num_children")
        probes = _integer(_message(partition, "query_spilling") or "", "max_spill_centers")
        iterations = _integer(partition, "max_clustering_iterations")
        rows = min(n, _integer(partition, "expected_sample_size"))
    return dict(num_docs=n, dimension=dimension, nlist=lists, nprobe=probes,
                kmeans_iterations=iterations, training_rows=rows)


def dkw_sample_count(n, observed, epsilon=0.01, delta=0.05):
    """Bound the full distance CDF error, conditional on the scanned region."""
    if not (n > 0 and 0 <= observed <= n and 0 < epsilon < 1 and 0 < delta < 1):
        raise ValueError("invalid DKWM inputs")
    fraction = (n - observed) / n
    return math.ceil(fraction * fraction * math.log(2 / delta) / (2 * epsilon * epsilon))


def sample_complement(n, observed_ids, count, rng):
    """Draw uniformly with replacement without materializing the complement."""
    excluded = np.sort(np.asarray(observed_ids, dtype=np.int64))
    if len(excluded) == n:
        if count:
            raise ValueError("cannot sample an empty complement")
        return np.empty(0, dtype=np.int64)
    if not len(excluded):
        return rng.integers(n, size=count, dtype=np.int64)
    fraction = (n - len(excluded)) / n
    pieces, total = [], 0
    while total < count:
        proposed = rng.integers(n, size=max(64, math.ceil((count - total) / fraction)), dtype=np.int64)
        positions = np.searchsorted(excluded, proposed)
        rejected = (positions < len(excluded)) & (excluded[np.minimum(positions, len(excluded) - 1)] == proposed)
        accepted = proposed[~rejected][:count - total]
        pieces.append(accepted)
        total += len(accepted)
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)


def weighted_lid_features(distances, weights, n):
    """Use exact scanned mass and estimated background mass at the six ranks."""
    order = np.argsort(distances, kind="stable")
    distances = np.maximum(np.asarray(distances, float)[order], EPS)
    weights = np.asarray(weights, float)[order]
    mass = np.cumsum(weights)
    log_mass = np.cumsum(weights * np.log(distances))
    ranks = np.minimum(n, np.maximum(20, np.ceil(n * np.asarray(PCTS)).astype(int)))
    indices = np.searchsorted(mass, ranks, side="left")
    lids = np.full(len(PCTS), np.nan)
    for i, (rank, position) in enumerate(zip(ranks, indices)):
        if position < len(mass):
            moment = mass[position] * np.log(distances[position]) - log_mass[position]
            if moment / (rank - 1) > EPS:
                lids[i] = (rank - 1) / moment
    finite = lids[np.isfinite(lids)]
    return dict(zip(["adapt_lid_p005", "adapt_lid_p01", "adapt_lid_p02", "adapt_lid_p05"], lids[2:]),
                adapt_lid_profile_mean=float(finite.mean()) if len(finite) else np.nan,
                adapt_lid_profile_max=float(finite.max()) if len(finite) else np.nan)


class PartitionScanner:
    """FP32 scans of selected cells. CUDA uses cuVS centers and CuPy products."""

    def __init__(self, docs, plan, device="cpu", seed=20261105):
        self.docs = docs
        self.plan = dict(plan)
        n, dimension = docs.shape
        lists, self.probes = int(plan["nlist"]), int(plan["nprobe"])
        if (n, dimension) != (plan["num_docs"], plan["dimension"]) or not 1 <= self.probes <= lists <= n:
            raise ValueError("partition plan does not match the corpus")
        self.xp = np
        self.devices = []
        if device != "cpu":
            import cupy as cp
            self.devices = [int(item.split(":")[-1]) for item in device.split(",")]
            cp.cuda.Device(self.devices[0]).use()
            self.xp = cp
        xp = self.xp
        if lists == 1:
            centers = np.zeros((1, dimension), np.float32)
        else:
            selected = np.sort(np.random.default_rng(_stable_seed(seed, "cuvs_training", n, dimension)).choice(
                n, min(n, int(plan["training_rows"])), replace=False))
            sample = np.ascontiguousarray(docs[selected], dtype=np.float32)
            if xp is np:
                import faiss
                km = faiss.Kmeans(dimension, lists, niter=int(plan["kmeans_iterations"]),
                                  seed=seed, min_points_per_centroid=1,
                                  max_points_per_centroid=max(1, len(sample)), verbose=False)
                km.train(sample)
                centers = km.centroids
            else:
                from cuvs.neighbors import ivf_flat
                params = ivf_flat.IndexParams(n_lists=lists, metric="inner_product",
                    kmeans_n_iters=int(plan["kmeans_iterations"]), kmeans_trainset_fraction=1.,
                    add_data_on_build=False, adaptive_centers=False, conservative_memory_allocation=True)
                index = ivf_flat.build(params, xp.asarray(sample))
                centers = np.asarray(index.centers).copy()
                del index
        self.centers = np.asarray(centers)
        labels = []
        self.shards = []
        if xp is np:
            self.values = docs
            for start in range(0, n, 4096):
                labels.append(np.argmax(docs[start:start + 4096] @ self.centers.T, axis=1))
        else:
            limits = np.linspace(0, n, len(self.devices) + 1, dtype=int)
            for device_id, lo, hi in zip(self.devices, limits[:-1], limits[1:]):
                with xp.cuda.Device(device_id):
                    values = xp.asarray(docs[lo:hi])
                    centroids = xp.asarray(self.centers)
                    for start in range(0, len(values), 4096):
                        labels.append(xp.asnumpy(xp.argmax(values[start:start + 4096] @ centroids.T, axis=1)))
                    self.shards.append((device_id, int(lo), int(hi), values))
        labels = np.concatenate(labels)
        self.order = np.argsort(labels, kind="stable")
        self.pointer = np.r_[0, np.cumsum(np.bincount(labels, minlength=lists))]

    def _cpu(self, value):
        return np.asarray(value) if self.xp is np else self.xp.asnumpy(value)

    def scan(self, query, minimum=40, exclude=None):
        xp = self.xp
        scores = self.centers @ query
        routes = np.lexsort((np.arange(len(scores)), -scores))
        pieces, size = [], 0
        for i, cell in enumerate(routes):
            ids = self.order[self.pointer[cell]:self.pointer[cell + 1]]
            pieces.append(ids)
            size += len(ids) - int(exclude is not None and np.any(ids == exclude))
            if i + 1 >= self.probes and size >= minimum:
                break
        ids = np.concatenate(pieces)
        if exclude is not None:
            ids = ids[ids != exclude]
        if xp is np:
            scores = self.values[ids] @ query
        else:
            scores = np.empty(len(ids), dtype=np.float32)
            for device_id, lo, hi, values in self.shards:
                positions = np.flatnonzero((ids >= lo) & (ids < hi))
                if len(positions):
                    with xp.cuda.Device(device_id):
                        scores[positions] = xp.asnumpy(values[xp.asarray(ids[positions] - lo)] @ xp.asarray(query))
        scores = scores.astype(np.float32, copy=False)
        return ids, scores


def compute_accelerated_features(queries, docs, query_offsets, plan=None, device="cpu",
                                 seed=20261027, epsilon=0.01, delta=0.05, int8_library=None):
    """Extract 13 features without constructing or searching an HNSW index."""
    n, dimension = docs.shape
    if n < 161:
        raise ValueError("at least 161 corpus vectors are needed")
    plan = select_partitions(n, dimension) if plan is None else plan
    scanner = PartitionScanner(docs, plan, device=device)
    quantized = QuantizedCorpus(docs, library=int8_library)
    corpus_mean = docs.mean(axis=0, dtype=np.float64)
    center_counts = {}
    rows = []
    for qid in np.asarray(query_offsets, dtype=np.int64):
        query = queries[qid]
        ids, scores = scanner.scan(query)
        order = np.lexsort((ids, -scores))
        nearest = ids[order[:40]]
        distances = np.maximum(1.0 - np.clip(scores.astype(float), -1.0, 1.0), EPS)
        first_ten = distances[order[:10]]
        count = dkw_sample_count(n, len(ids), epsilon, delta)
        rng = np.random.default_rng(_stable_seed(seed, "dkw_complement", int(qid)))
        sampled = sample_complement(n, ids, count, rng)
        unique, inverse = np.unique(sampled, return_inverse=True)
        far = np.maximum(1.0 - np.clip(quantized.scores(query, unique)[inverse].astype(float), -1.0, 1.0), EPS)
        weight = (n - len(ids)) / count if count else 0.0
        row = weighted_lid_features(np.r_[distances, far], np.r_[np.ones(len(ids)), np.full(count, weight)], n)
        row.update(query_offset=int(qid), rc10=(1 - query @ corpus_mean) / first_ten[-1],
                   dsp10=first_ten.mean() * ((1 / distances).sum() - (1 / first_ten).sum()
                                           + weight * (1 / far).sum()) / n)
        for k in (10, 20, 40):
            row[f"qdir_erank_k{k}"] = normalized_direction_effective_rank(query, docs[nearest], k)
        for center in nearest:
            if int(center) not in center_counts:
                candidates, candidate_scores = scanner.scan(docs[center], minimum=160, exclude=int(center))
                chosen = np.lexsort((candidates, -candidate_scores))[:160]
                vectors = docs[candidates[chosen]]
                cd = np.maximum(1 - np.clip(candidate_scores[chosen].astype(float), -1, 1), 1e-12)
                between = np.maximum(1 - np.clip(vectors @ vectors.T, -1, 1), 1e-12)
                center_counts[int(center)] = retained_neighbor_count(cd, between)
        counts = np.asarray([center_counts[int(center)] for center in nearest])
        row[PRUNING_FEATURES[0]], row[PRUNING_FEATURES[1]] = counts[:10].mean(), counts.mean()
        rows.append(row)
    return pd.DataFrame(rows)[["query_offset", *QUERY_FEATURES]]
