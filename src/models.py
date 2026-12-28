"""Two-stage session recommender with weighted co-visitation and LightGBM ranking."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import chain
from typing import Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker


RANKING_FEATURES = [
    "covis_score",
    "covis_last",
    "log_pop_total",
    "log_pop_7d",
    "same_last_category",
    "same_session_category",
    "log_category_popularity",
    "source_recency",
    "candidate_rank",
    "session_length",
    "available",
    "in_session",
    "repeat_rank",
    "repeat_count",
]
EVENT_WEIGHTS = {"view": 1.0, "addtocart": 3.0, "transaction": 5.0}


class SessionCandidateRetriever:
    """Retrieve products from weighted session co-visitation with popularity fallback."""

    def __init__(self, top_k_per_item: int = 100, max_pair_distance: int = 10):
        self.top_k_per_item = top_k_per_item
        self.max_pair_distance = max_pair_distance
        self.covisitation: dict[int, dict[int, float]] = {}
        self.item_popularity: dict[int, float] = {}
        self.item_recent_popularity: dict[int, float] = {}
        self.item_categories: dict[int, int] = {}
        self.item_availability: dict[int, int] = {}
        self.category_popularity: dict[int, list[int]] = {}
        self.global_popularity: list[int] = []

    def fit(self, events: pd.DataFrame) -> "SessionCandidateRetriever":
        required = {"session_id", "timestamp", "itemid", "event", "categoryid"}
        missing = required.difference(events.columns)
        if missing:
            raise ValueError(f"Missing event columns: {', '.join(sorted(missing))}")
        if events.empty:
            raise ValueError("Cannot fit the candidate retriever on an empty event table.")

        data = events.sort_values(["session_id", "timestamp"])
        cutoff = int(data["timestamp"].max()) - 7 * 24 * 60 * 60 * 1000
        popularity: Counter[int] = Counter()
        recent_popularity: Counter[int] = Counter()
        category_popularity: Counter[tuple[int, int]] = Counter()
        item_categories: dict[int, int] = {}
        pair_scores: dict[int, Counter[int]] = defaultdict(Counter)

        for item, event, category, timestamp in data[
            ["itemid", "event", "categoryid", "timestamp"]
        ].itertuples(index=False, name=None):
            item_id = int(item)
            weight = EVENT_WEIGHTS.get(str(event), 1.0)
            popularity[item_id] += weight
            if int(timestamp) >= cutoff:
                recent_popularity[item_id] += weight
            category_id = int(category)
            if category_id >= 0:
                category_popularity[(category_id, item_id)] += weight
        latest_categories = (
            events.sort_values("timestamp")
            .drop_duplicates("itemid", keep="last")[["itemid", "categoryid"]]
        )
        item_categories = {
            int(item_id): int(category_id)
            for item_id, category_id in latest_categories.itertuples(index=False, name=None)
            if int(category_id) >= 0
        }
        latest_availability = (
            events.sort_values("timestamp")
            .drop_duplicates("itemid", keep="last")[["itemid", "available"]]
            if "available" in events.columns
            else pd.DataFrame(columns=["itemid", "available"])
        )
        item_availability = {
            int(item_id): int(available)
            for item_id, available in latest_availability.itertuples(index=False, name=None)
            if pd.notna(available)
        }

        sess_arr = data["session_id"].to_numpy()
        item_arr = data["itemid"].to_numpy(dtype=np.int64)
        weight_arr = (
            data["event"]
            .astype(str)
            .map(EVENT_WEIGHTS)
            .fillna(1.0)
            .to_numpy(dtype=np.float64)
        )
        boundaries = np.flatnonzero(sess_arr[1:] != sess_arr[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(sess_arr)]))

        for s_idx, e_idx in zip(starts, ends):
            if e_idx - s_idx < 2:
                continue
            if e_idx - s_idx > self.max_pair_distance + 1:
                s_idx = e_idx - (self.max_pair_distance + 1)
            item_ids = item_arr[s_idx:e_idx].tolist()
            event_weights = weight_arr[s_idx:e_idx].tolist()
            n_items = len(item_ids)
            for source_index in range(n_items - 1):
                source_id = item_ids[source_index]
                end = min(n_items, source_index + self.max_pair_distance + 1)
                src_bucket = pair_scores[source_id]
                for target_index in range(source_index + 1, end):
                    target_id = item_ids[target_index]
                    if source_id != target_id:
                        src_bucket[target_id] += (
                            event_weights[target_index] / (target_index - source_index)
                        )

        self.covisitation = {
            source: dict(
                scores.most_common(self.top_k_per_item)
            )
            for source, scores in pair_scores.items()
        }
        self.item_popularity = dict(popularity)
        self.item_recent_popularity = dict(recent_popularity)
        self.item_categories = item_categories
        self.item_availability = item_availability
        categories: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for (category_id, item_id), score in category_popularity.items():
            categories[category_id].append((item_id, score))
        self.category_popularity = {
            category_id: [
                item_id
                for item_id, _ in sorted(items, key=lambda pair: pair[1], reverse=True)
            ]
            for category_id, items in categories.items()
        }
        self.global_popularity = sorted(
            self.item_popularity,
            key=lambda item_id: (
                self.item_recent_popularity.get(item_id, 0.0),
                self.item_popularity.get(item_id, 0.0),
            ),
            reverse=True,
        )
        return self

    def candidate_frame(
        self,
        session_items: Sequence[int],
        top_k: int = 100,
    ) -> pd.DataFrame:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        history = [int(item) for item in session_items]
        seen = set(history)
        scores: Counter[int] = Counter()
        last_scores: Counter[int] = Counter()
        candidate_recency: dict[int, float] = {}
        for reverse_position, source_id in enumerate(reversed(history)):
            recency = float(np.exp(-0.35 * reverse_position))
            for candidate_id, score in self.covisitation.get(source_id, {}).items():
                if candidate_id in seen:
                    continue
                scores[candidate_id] += float(score) * recency
                candidate_recency[candidate_id] = max(
                    candidate_recency.get(candidate_id, 0.0), recency
                )
                if reverse_position == 0:
                    last_scores[candidate_id] += float(score)

        last_category = self.item_categories.get(history[-1], -1) if history else -1
        session_categories = {
            self.item_categories[item_id]
            for item_id in history
            if item_id in self.item_categories
        }

        # Add category/global popular products so sparse and cold-start sessions still get results.
        category_fallback = (
            self.category_popularity.get(last_category, []) if last_category >= 0 else []
        )
        for item_id in chain(category_fallback, self.global_popularity):
            if item_id not in seen and item_id not in scores:
                scores[item_id] = 0.0
            if len(scores) >= top_k * 3:
                break

        ranked = sorted(
            scores,
            key=lambda item_id: (
                scores[item_id],
                self.item_recent_popularity.get(item_id, 0.0),
                self.item_popularity.get(item_id, 0.0),
            ),
            reverse=True,
        )
        ranked = ranked[:top_k]
        ranked = ranked[:top_k]
        repeats = list(dict.fromkeys(reversed(history)))
        ranked = (repeats + ranked)[:top_k]

        n_ranked = len(ranked)
        if n_ranked == 0:
            return pd.DataFrame(columns=["itemid", *RANKING_FEATURES])

        pop_total_arr = np.array([self.item_popularity.get(it, 0.0) for it in ranked], dtype=np.float64)
        pop_7d_arr = np.array([self.item_recent_popularity.get(it, 0.0) for it in ranked], dtype=np.float64)
        cat_arr = [self.item_categories.get(it, -1) for it in ranked]
        cat_len_arr = np.array(
            [len(self.category_popularity.get(c, ())) if c >= 0 else 0 for c in cat_arr],
            dtype=np.float64,
        )
        return pd.DataFrame({
            "itemid": ranked,
            "covis_score": [float(scores[it]) for it in ranked],
            "covis_last": [float(last_scores.get(it, 0.0)) for it in ranked],
            "log_pop_total": np.log1p(pop_total_arr),
            "log_pop_7d": np.log1p(pop_7d_arr),
            "same_last_category": [int(last_category >= 0 and c == last_category) for c in cat_arr],
            "same_session_category": [int(c >= 0 and c in session_categories) for c in cat_arr],
            "log_category_popularity": np.log1p(cat_len_arr),
            "source_recency": [float(candidate_recency.get(it, 0.0)) for it in ranked],
            "candidate_rank": np.arange(1.0, n_ranked + 1.0, dtype=np.float64),
            "session_length": np.full(n_ranked, float(len(history)), dtype=np.float64),
            "available": [float(self.item_availability.get(it, -1)) for it in ranked],
            "in_session": [int(it in seen) for it in ranked],
            "repeat_rank": [repeats.index(it) + 1 if it in seen else 0 for it in ranked],
            "repeat_count": [history.count(it) for it in ranked],
        })

    def retrieve(self, session_items: Sequence[int], top_k: int = 100) -> list[int]:
        """Return ordered candidate item ids."""
        return self.candidate_frame(session_items, top_k=top_k)["itemid"].astype(int).tolist()


class TwoStageRecommender:
    """Co-visitation candidate generator followed by a LightGBM learning-to-rank model."""

    def __init__(
        self,
        retriever: SessionCandidateRetriever,
        candidate_count: int = 100,
        n_estimators: int = 300,
        random_state: int = 42,
    ):
        self.retriever = retriever
        self.candidate_count = candidate_count
        self.ranker = LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=40,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
        self.is_fitted = False

    def fit(
        self,
        features: pd.DataFrame,
        labels: Sequence[int],
        groups: Sequence[int],
    ) -> "TwoStageRecommender":
        if features.empty or len(features) != len(labels):
            raise ValueError("Ranking features and labels must be non-empty and aligned.")
        if sum(groups) != len(features) or not groups:
            raise ValueError("Ranking groups must sum to the number of feature rows.")
        if not any(labels):
            raise ValueError("Ranking training data must contain at least one positive label.")
        self.ranker.fit(
            features[RANKING_FEATURES],
            np.asarray(labels, dtype=np.int32),
            group=list(groups),
        )
        self.is_fitted = True
        return self

    def recommend(
        self,
        session_items: Sequence[int],
        top_k: int = 20,
    ) -> list[tuple[int, float]]:
        if not self.is_fitted:
            raise RuntimeError("The recommender must be fitted before calling recommend().")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        candidates = self.retriever.candidate_frame(
            session_items, top_k=max(self.candidate_count, top_k)
        )
        if candidates.empty:
            return []
        scores = self.ranker.predict(candidates[RANKING_FEATURES])
        candidates = candidates.assign(_score=scores).sort_values(
            ["_score", "candidate_rank"], ascending=[False, True]
        )
        return [
            (int(item_id), float(score))
            for item_id, score in zip(
                candidates["itemid"].head(top_k),
                candidates["_score"].head(top_k),
            )
        ]
