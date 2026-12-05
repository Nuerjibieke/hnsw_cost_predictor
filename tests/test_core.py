"""Small numerical and model round-trip checks; no paper datasets required."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from hnsw_cost.accelerated import (compute_accelerated_features, dkw_sample_count,
                                  sample_complement, weighted_lid_features)
from hnsw_cost.features import (COST_FEATURES, PCTS, QUERY_FEATURES, compute_distance_features,
                               compute_final_query_features, cosine_distances,
                               retained_neighbor_count)
from hnsw_cost.model import joint_holdout_masks
from hnsw_cost.predictors import CostPredictor, RecallPredictor, equal_group_weights
from hnsw_cost.quantization import QuantizedCorpus
from hnsw_cost.vector_io import l2_normalize


class CoreChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(31)
        cls.docs = l2_normalize(rng.normal(size=(180, 16)).astype(np.float32))
        cls.queries = l2_normalize(rng.normal(size=(4, 16)).astype(np.float32))

    def test_exact_distance_definitions(self):
        distances = cosine_distances(self.queries, self.docs)
        actual, _ = compute_distance_features(distances)
        ordered = np.sort(distances, axis=1)
        np.testing.assert_allclose(actual["rc10"], distances.mean(1) / ordered[:, 9])
        np.testing.assert_allclose(actual["dsp10"], ordered[:, :10].mean(1) * (1 / ordered[:, 10:]).sum(1) / len(self.docs))
        for percent, column in zip(PCTS[2:], ["adapt_lid_p005", "adapt_lid_p01", "adapt_lid_p02", "adapt_lid_p05"]):
            rank = max(20, int(np.ceil(percent * len(self.docs))))
            expected = (rank - 1) / np.log(ordered[:, rank - 1:rank] / ordered[:, :rank - 1]).sum(1)
            np.testing.assert_allclose(actual[column], expected)
        weighted = weighted_lid_features(distances[0], np.ones(len(self.docs)), len(self.docs))
        for column in weighted:
            np.testing.assert_allclose(weighted[column], actual[column][0], rtol=1e-10)

    def test_pruning_uses_strict_inequality_and_cap(self):
        center = np.ones(3)
        between = np.array([[0, 0.5, 1], [0.5, 0, 1], [1, 1, 0]])
        self.assertEqual(retained_neighbor_count(center, between), 2)
        self.assertEqual(retained_neighbor_count(center, between, cap=1), 1)

    def test_full_scan_matches_exact_features(self):
        exact = compute_final_query_features(self.queries, self.docs, np.arange(4))
        plan = dict(num_docs=180, dimension=16, nlist=1, nprobe=1, kmeans_iterations=0, training_rows=0)
        accelerated = compute_accelerated_features(self.queries, self.docs, np.arange(4), plan=plan)
        self.assertEqual(list(exact.columns), ["query_offset", *QUERY_FEATURES])
        np.testing.assert_allclose(exact[QUERY_FEATURES], accelerated[QUERY_FEATURES], rtol=2e-6, atol=2e-6)

    def test_partitioned_sampling_path(self):
        plan = dict(num_docs=180, dimension=16, nlist=4, nprobe=1, kmeans_iterations=3, training_rows=180)
        result = compute_accelerated_features(self.queries[:1], self.docs, [0], plan=plan)
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue(1 <= result.full_neighborhood_pruning_mean.iloc[0] <= 64)

    def test_complement_and_dkw_budget(self):
        excluded = np.array([0, 3, 4, 10])
        samples = sample_complement(12, excluded, 2000, np.random.default_rng(7))
        self.assertEqual(set(samples), set(range(12)) - set(excluded))
        self.assertGreater(len(samples), len(np.unique(samples)))
        count = dkw_sample_count(1000, 100)
        self.assertLessEqual(2 * np.exp(-2 * count * (0.01 / 0.9) ** 2), 0.05)
        self.assertEqual(dkw_sample_count(1000, 1000), 0)

    def test_integer_scores(self):
        vectors = np.vstack([self.docs, np.zeros((1, 16), np.float32)])
        quant = QuantizedCorpus(vectors)
        ids = np.array([0, 17, 17, 180, 51])
        for query in [self.queries[0], np.zeros(16, np.float32)]:
            scale = np.float32(max(np.max(np.abs(query)) / 127, 0))
            if scale == 0:
                scale = np.float32(1)
            code = np.rint(query / scale).clip(-127, 127).astype(np.int64)
            dot = quant.codes[ids, :16].astype(np.int64) @ code
            expected = dot.astype(np.float32) * quant.scales[ids] * scale
            np.testing.assert_array_equal(quant.scores(query, ids), expected)
            if os.environ.get("GEOCOST_INT8_LIBRARY"):
                native = QuantizedCorpus(vectors, library=os.environ["GEOCOST_INT8_LIBRARY"])
                np.testing.assert_array_equal(native.scores(query, ids), expected)

    def test_joint_holdout_and_group_weights(self):
        train, test = joint_holdout_masks(["a", "a", "b", "b"], ["x", "y", "x", "y"], "a", "x")
        np.testing.assert_array_equal(train, [False, False, False, True])
        np.testing.assert_array_equal(test, [True, False, False, False])
        frame = pd.DataFrame(dict(dataset=["a", "a", "a", "b"], model_slug=["x"] * 4, k=[10, 10, 20, 20]))
        frame["weight"] = equal_group_weights(frame, ["dataset", "model_slug", "k"])
        np.testing.assert_allclose(frame.groupby(["dataset", "model_slug", "k"]).weight.sum(), 4 / 3)

    def test_predictor_round_trip(self):
        rng = np.random.default_rng(12)
        frame = pd.DataFrame(rng.uniform(1, 3, (48, len(COST_FEATURES))), columns=COST_FEATURES)
        frame["dataset"] = np.repeat(["a", "b"], 24)
        frame["model_slug"] = np.tile(np.repeat(["x", "y"], 12), 2)
        frame["k"], frame["ef_search"], frame["num_docs"] = 10, 32, 180
        frame["true_log_cost"] = rng.uniform(3, 5, len(frame))
        frame["recall"] = rng.uniform(0.5, 1, len(frame))
        frame.loc[0, "rc10"] = np.nan
        cost = CostPredictor().fit(frame, epochs=2, batch_size=16, threads=1)
        recall = RecallPredictor().fit(frame, trees=4, threads=1)
        self.assertEqual(len(cost.networks), 3)
        with tempfile.TemporaryDirectory() as folder:
            cost.save(Path(folder) / "cost")
            recall.save(Path(folder) / "recall")
            np.testing.assert_array_equal(cost.predict(frame), CostPredictor.load(Path(folder) / "cost").predict(frame))
            np.testing.assert_array_equal(recall.predict(frame), RecallPredictor.load(Path(folder) / "recall").predict(frame))
        self.assertTrue((cost.predict(frame) >= 1).all())
        self.assertTrue(((recall.predict(frame) >= 0) & (recall.predict(frame) <= 1)).all())

    def test_recall_constraint_selection(self):
        path = Path(__file__).resolve().parents[1] / "experiments/model_selection.py"
        spec = importlib.util.spec_from_file_location("selection", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        frame = pd.DataFrame(dict(model_slug=["a", "a", "b"], hnsw_M=[16] * 3,
            hnsw_ef_construction=[80] * 3, ef_search=[16, 32, 32], k=[10] * 3,
            distance_computations=[50, 100, 120], recall=[0.5, 0.9, 0.95],
            pred_cost=[45, 90, 115], pred_recall=[0.9, 0.9, 0.95]))
        # A correct model name alone is insufficient: its chosen setting fails.
        self.assertFalse(module.decisions_from_predictions(frame, [0.8], True)[0]["correct"])
        frame.loc[0, "pred_recall"] = 0.5
        self.assertTrue(module.decisions_from_predictions(frame, [0.8], True)[0]["correct"])
        frame["pred_recall"] = 0.1
        self.assertFalse(module.decisions_from_predictions(frame, [0.8], True)[0]["correct"])


if __name__ == "__main__":
    unittest.main()
