"""Train, evaluate and persist the two-stage session recommender."""

from __future__ import annotations

import argparse
import json
import time
from itertools import chain
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluate import evaluate_session_recommendations
from src.models import RANKING_FEATURES, SessionCandidateRetriever, TwoStageRecommender


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = MODEL_DIR / "sloppee_ranker.joblib"
REPORT_PATH = MODEL_DIR / "evaluation.json"


def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed split not found: {path}")
    return pd.read_parquet(path)


def session_sequences(events: pd.DataFrame):
    for session_id, group in events.groupby("session_id", sort=False):
        ordered = group.sort_values("timestamp")
        items = ordered["itemid"].astype(int).tolist()
        if len(items) >= 2:
            yield int(session_id), items


def make_training_rows(
    events: pd.DataFrame,
    retriever: SessionCandidateRetriever,
    max_sessions: int,
    candidate_count: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, list[int], dict[str, int]]:
    starts = events.groupby("session_id", sort=False)["session_start"].first().sort_values()
    split_index = max(1, int(len(starts) * 0.8))
    history_session_ids = set(starts.index[:split_index])
    ranking_session_ids = starts.index[split_index:]
    if len(ranking_session_ids) > max_sessions:
        rng = np.random.default_rng(seed)
        ranking_session_ids = np.sort(
            rng.choice(ranking_session_ids.to_numpy(), size=max_sessions, replace=False)
        )

    history = events.loc[events["session_id"].isin(history_session_ids)]
    retriever.fit(history)
    ranking_events = events.loc[events["session_id"].isin(ranking_session_ids)]

    feature_rows: list[pd.DataFrame] = []
    labels: list[int] = []
    groups: list[int] = []
    retrieval_hits = 0
    sampled_contexts = 0
    examples = 0
    for _, items in session_sequences(ranking_events):
        prefix = items[:-1][-50:]
        target = items[-1]
        retrieved = retriever.candidate_frame(prefix, top_k=candidate_count)
        sampled_contexts += 1
        is_retrieved = target in set(retrieved["itemid"].astype(int))
        retrieval_hits += int(is_retrieved)
        if not is_retrieved:
            continue
        candidates = retrieved
        if candidates.empty:
            continue
        feature_rows.append(candidates[RANKING_FEATURES])
        labels.extend((candidates["itemid"].to_numpy() == target).astype(int).tolist())
        groups.append(len(candidates))
        examples += 1

    if not feature_rows:
        raise ValueError("No ranking training examples were generated.")
    features = pd.concat(feature_rows, ignore_index=True)
    stats = {
        "base_history_sessions": len(history_session_ids),
        "sampled_contexts": sampled_contexts,
        "ranking_sessions": examples,
        "candidate_recall": retrieval_hits / max(sampled_contexts, 1),
    }
    return features, np.asarray(labels, dtype=np.int32), groups, stats


def evaluate_model(
    model: TwoStageRecommender,
    val_events: pd.DataFrame,
    split_name: str = "validation",
) -> dict[str, Any]:
    retriever = model.retriever
    ground_truth: dict[int, list[int]] = {}
    model_predictions: dict[int, list[int]] = {}
    popularity_predictions: dict[int, list[int]] = {}
    category_predictions: dict[int, list[int]] = {}
    candidate_groups: list[tuple[int, pd.DataFrame]] = []
    feature_frames: list[pd.DataFrame] = []
    retrieval_hits = 0
    cold_targets = 0
    lengths: dict[int, int] = {}

    for session_id, items in session_sequences(val_events):
        prefix = items[:-1][-50:]
        target = items[-1]
        candidates = retriever.candidate_frame(prefix, top_k=model.candidate_count)
        candidate_items = candidates["itemid"].astype(int).tolist()
        retrieval_hits += int(target in set(candidate_items))
        cold_targets += int(target not in retriever.item_popularity)
        lengths[session_id] = len(items)
        ground_truth[session_id] = [target]
        candidate_groups.append((session_id, candidates))
        if not candidates.empty:
            feature_frames.append(candidates[RANKING_FEATURES])
        seen_prefix = set(prefix)
        popularity_predictions[session_id] = [
            item_id for item_id in retriever.global_popularity if item_id not in seen_prefix
        ][:20]

        last_category = retriever.item_categories.get(prefix[-1], -1)
        category_order = retriever.category_popularity.get(last_category, [])
        category_recommendations = []
        added_items = set()
        for item_id in chain(category_order, retriever.global_popularity):
            if item_id not in seen_prefix and item_id not in added_items:
                category_recommendations.append(item_id)
                added_items.add(item_id)
                if len(category_recommendations) == 20:
                    break
        category_predictions[session_id] = category_recommendations

    all_features = pd.concat(feature_frames, ignore_index=True)
    all_scores = model.ranker.predict(all_features)
    cursor = 0
    for session_id, candidates in candidate_groups:
        group_size = len(candidates)
        ranked = candidates.assign(_score=all_scores[cursor : cursor + group_size])
        cursor += group_size
        model_predictions[session_id] = (
            ranked.sort_values(["_score", "candidate_rank"], ascending=[False, True])
            ["itemid"]
            .head(20)
            .astype(int)
            .tolist()
        )

    # Measure end-to-end single-session latency on a bounded sample; rank all sessions in batch above.
    latencies_ms = []
    for _, items in zip(range(200), session_sequences(val_events)):
        start = time.perf_counter()
        model.recommend(items[:-1][-50:], top_k=20)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    catalog_items = set(retriever.item_popularity)
    report: dict[str, Any] = {
        f"{split_name}_sessions": len(ground_truth),
        f"candidate_recall_at_{model.candidate_count}": retrieval_hits / max(len(ground_truth), 1),
        "cold_target_rate": cold_targets / max(len(ground_truth), 1),
        "inference_latency_ms_mean": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "inference_latency_ms_p95": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "ranker_feature_importance": {
            feature: int(importance)
            for feature, importance in zip(
                RANKING_FEATURES, model.ranker.feature_importances_
            )
        },
        "models": {},
        "by_session_length": {},
        "by_target_seen_in_train": {},
    }
    predictions_by_name = {
        "co_visitation_lightgbm": model_predictions,
        "recent_popularity": popularity_predictions,
        "same_category_popularity": category_predictions,
    }
    for name, predictions in predictions_by_name.items():
        report["models"][name] = evaluate_session_recommendations(
            predictions, ground_truth, catalog_items=catalog_items, k=20
        )

    length_groups = {
        "2": {sid for sid, length in lengths.items() if length == 2},
        "3-5": {sid for sid, length in lengths.items() if 3 <= length <= 5},
        "6-10": {sid for sid, length in lengths.items() if 6 <= length <= 10},
        "11+": {sid for sid, length in lengths.items() if length >= 11},
    }
    for bucket, session_ids in length_groups.items():
        if session_ids:
            subset_truth = {sid: ground_truth[sid] for sid in session_ids}
            report["by_session_length"][bucket] = evaluate_session_recommendations(
                {sid: model_predictions[sid] for sid in session_ids},
                subset_truth,
                catalog_items=catalog_items,
                k=20,
            )

    seen_targets = {
        sid: int(ground_truth[sid][0] in retriever.item_popularity)
        for sid in ground_truth
    }
    for label, session_ids in (
        ("seen_in_train", {sid for sid, seen in seen_targets.items() if seen}),
        ("unseen_in_train", {sid for sid, seen in seen_targets.items() if not seen}),
    ):
        if session_ids:
            report["by_target_seen_in_train"][label] = evaluate_session_recommendations(
                {sid: model_predictions[sid] for sid in session_ids},
                {sid: ground_truth[sid] for sid in session_ids},
                catalog_items=catalog_items,
                k=20,
            )
    return report


def train(
    max_training_sessions: int = 12_000,
    candidate_count: int = 100,
    n_estimators: int = 300,
) -> dict[str, Any]:
    train_events = load_split("train")
    val_events = load_split("val")
    retriever = SessionCandidateRetriever()
    print("Preparing temporal ranking examples...", flush=True)
    features, labels, groups, training_stats = make_training_rows(
        train_events,
        retriever,
        max_sessions=max_training_sessions,
        candidate_count=candidate_count,
        seed=42,
    )
    print(
        f"Fitting LightGBM on {len(groups):,} sessions and {len(features):,} candidates...",
        flush=True,
    )
    model = TwoStageRecommender(
        retriever=retriever,
        candidate_count=candidate_count,
        n_estimators=n_estimators,
    ).fit(features, labels, groups)
    print("Refitting candidate retrieval on the full training split...", flush=True)
    model.retriever.fit(train_events)
    print("Evaluating on the validation split...", flush=True)
    report = {
        "training": {
            **training_stats,
            "training_examples": len(groups),
            "training_candidates": len(features),
            "positive_labels": int(labels.sum()),
            "candidate_count": candidate_count,
            "n_estimators": n_estimators,
        },
        "validation": evaluate_model(model, val_events),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACT_PATH, compress=3)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Model saved to {ARTIFACT_PATH}")
    print(f"Validation report saved to {REPORT_PATH}")
    return report


def evaluate_saved_model(split_name: str) -> dict[str, Any]:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {ARTIFACT_PATH}")
    model = joblib.load(ARTIFACT_PATH)
    split_report = evaluate_model(model, load_split(split_name), split_name=split_name)
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    report[split_name] = split_report
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(split_report, indent=2, ensure_ascii=False))
    print(f"Evaluation report updated at {REPORT_PATH}")
    return split_report


def refit_saved_retriever() -> None:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {ARTIFACT_PATH}")
    model = joblib.load(ARTIFACT_PATH)
    model.retriever.fit(load_split("train"))
    joblib.dump(model, ARTIFACT_PATH, compress=3)
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    report["validation"] = evaluate_model(model, load_split("val"), split_name="validation")
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["validation"], indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-training-sessions", type=int, default=12_000)
    parser.add_argument("--candidate-count", type=int, default=100)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--evaluate-only-split", choices=["val", "test"])
    parser.add_argument("--refit-retriever-only", action="store_true")
    args = parser.parse_args()
    if args.refit_retriever_only:
        refit_saved_retriever()
        return
    if args.evaluate_only_split:
        evaluate_saved_model(args.evaluate_only_split)
        return
    train(
        max_training_sessions=args.max_training_sessions,
        candidate_count=args.candidate_count,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
