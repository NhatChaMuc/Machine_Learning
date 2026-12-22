import unittest

import numpy as np
import pandas as pd

from src.models import RANKING_FEATURES, SessionCandidateRetriever, TwoStageRecommender
from src.train_model import make_training_rows


class FixedRetriever:
    def fit(self, events):
        return self

    def candidate_frame(self, session_items, top_k):
        item_id = 208
        features = {feature: 0.0 for feature in RANKING_FEATURES}
        features["candidate_rank"] = 1.0
        return pd.DataFrame([{"itemid": item_id, **features}])


class SessionRecommenderTests(unittest.TestCase):
    def setUp(self):
        sessions = [
            [1, 2, 3],
            [1, 2, 4],
            [2, 3, 4],
            [1, 3, 5],
            [2, 4, 5],
            [3, 4, 1],
        ]
        rows = []
        for session_id, items in enumerate(sessions):
            for position, item_id in enumerate(items):
                rows.append({
                    "session_id": session_id,
                    "timestamp": session_id * 10_000 + position,
                    "itemid": item_id,
                    "event": "view",
                    "categoryid": item_id % 2,
                })
        self.events = pd.DataFrame(rows)
        self.retriever = SessionCandidateRetriever(top_k_per_item=10).fit(self.events)

    def test_candidate_retrieval_uses_cooccurrence_and_excludes_seen_items(self):
        candidates = self.retriever.retrieve([1, 2], top_k=5)

        self.assertIn(3, candidates)
        self.assertNotIn(1, candidates)
        self.assertNotIn(2, candidates)

    def test_source_recency_uses_the_source_that_retrieved_candidate(self):
        candidates = self.retriever.candidate_frame([1, 2], top_k=5).set_index("itemid")

        self.assertEqual(candidates.loc[3, "source_recency"], 1.0)

    def test_ranker_training_skips_targets_missed_by_retrieval(self):
        rows = []
        for session_id in range(10):
            for position, item_id in enumerate([100 + session_id, 200 + session_id]):
                rows.append({
                    "session_id": session_id,
                    "session_start": session_id,
                    "timestamp": session_id * 10 + position,
                    "itemid": item_id,
                    "event": "view",
                    "categoryid": 1,
                })

        features, labels, groups, stats = make_training_rows(
            pd.DataFrame(rows),
            FixedRetriever(),
            max_sessions=10,
            candidate_count=5,
            seed=42,
        )

        self.assertEqual(stats["sampled_contexts"], 2)
        self.assertEqual(stats["ranking_sessions"], 1)
        self.assertEqual(stats["candidate_recall"], 0.5)
        self.assertEqual(int(labels.sum()), 1)
        self.assertEqual(groups, [1])
        self.assertEqual(len(features), 1)

    def test_lightgbm_ranker_returns_scored_items(self):
        candidates = self.retriever.candidate_frame([1, 2], top_k=5)
        feature_frames = [candidates[RANKING_FEATURES]] * 6
        labels = np.tile([1] + [0] * (len(candidates) - 1), 6)
        groups = [len(candidates)] * 6

        model = TwoStageRecommender(
            retriever=self.retriever,
            candidate_count=5,
            n_estimators=5,
        ).fit(pd.concat(feature_frames, ignore_index=True), labels, groups)
        predictions = model.recommend([1, 2], top_k=3)

        self.assertEqual(len(predictions), 3)
        self.assertTrue(all(isinstance(item_id, int) for item_id, _ in predictions))
        self.assertTrue(all(isinstance(score, float) for _, score in predictions))


if __name__ == "__main__":
    unittest.main()
