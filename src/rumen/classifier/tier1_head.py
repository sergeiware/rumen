"""Tier-1 linear head: a multinomial logistic regression on the embedder's vectors.

The centroid classifier maps a cosine to [0, 1] and accepts a concept above a fixed floor, which
caps topic recall near 25% at the 0.90 precision floor. The head learns a boundary between the
concepts instead and accepts the top class when its probability clears a threshold. The threshold
is chosen on the gold set by cross-validation (:func:`calibrate_threshold`) so that the deployed
precision claim is measured out-of-fold, not on the items that picked the threshold.

Prediction is a numpy softmax over the stored weights, so scikit-learn is needed only to fit.
The head is flat: it returns one concept per item. A facet with ancestors falls through to Tier 2
because the cascade only accepts a closed concept path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rumen.embeddings import EmbeddingProvider, get_default_provider

DEFAULT_C = 10.0
_BOOTSTRAPS = 2000
_FOLDS = 5
_SEED = 7
_THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.01), 2)


class FacetLinearHeadClassifier:
    """Per-facet linear head; the same scoring surface the cascade uses on the centroid model."""

    def __init__(
        self,
        facet: str,
        provider: EmbeddingProvider | None = None,
        *,
        c: float = DEFAULT_C,
        threshold: float = 0.5,
    ) -> None:
        self.facet = facet
        self.provider = provider or get_default_provider()
        self.c = c
        self.threshold = threshold
        self._labels: list[int] = []
        self._weights = np.zeros((0, 0), dtype=np.float64)
        self._bias = np.zeros(0, dtype=np.float64)

    @property
    def labels(self) -> list[int]:
        return list(self._labels)

    def fit(self, examples: list[tuple[str, int]]) -> FacetLinearHeadClassifier:
        """Fit the head on ``(text, concept_id)`` examples."""
        from sklearn.linear_model import LogisticRegression

        vectors = np.asarray(self.provider.embed([text for text, _ in examples]))
        concept_ids = np.array([concept_id for _, concept_id in examples])
        model = LogisticRegression(C=self.c, max_iter=400).fit(vectors, concept_ids)
        self._labels = [int(label) for label in model.classes_]
        weights, bias = np.asarray(model.coef_), np.asarray(model.intercept_)
        if len(self._labels) == 2:
            weights, bias = (
                np.vstack([-weights[0], weights[0]]) / 2,
                np.array([-bias[0], bias[0]]) / 2,
            )
        self._weights, self._bias = weights, bias
        return self

    def probabilities(self, vectors: np.ndarray) -> np.ndarray:
        """Class probabilities, one row per vector, columns in ``labels`` order."""
        logits = np.asarray(vectors) @ self._weights.T + self._bias
        logits = logits - logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        return weights / weights.sum(axis=1, keepdims=True)

    def raw_scores(self, text: str) -> dict[int, float]:
        """Probability of each concept for ``text``."""
        if not self._labels:
            return {}
        probabilities = self.probabilities(np.asarray(self.provider.embed([text])))[0]
        return {label: float(p) for label, p in zip(self._labels, probabilities, strict=True)}

    def assign_scores(
        self, scores: Mapping[int, float], *, path_consistency_floor: float
    ) -> dict[int, float]:
        """Accept the top concept when its probability reaches the head's own threshold.

        ``path_consistency_floor`` is the centroid model's cosine floor and means nothing for a
        probability, so it is ignored; the calibrated ``threshold`` replaces it.
        """
        if not scores:
            return {}
        concept_id, score = max(scores.items(), key=lambda item: item[1])
        return {concept_id: score} if score >= self.threshold else {}

    def assign(self, text: str, *, path_consistency_floor: float) -> dict[int, float]:
        return self.assign_scores(
            self.raw_scores(text), path_consistency_floor=path_consistency_floor
        )

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            np.savez(
                fh,
                facet=np.array(self.facet),
                labels=np.array(self._labels, dtype=np.int64),
                weights=self._weights,
                bias=self._bias,
                c=np.array(self.c, dtype=np.float64),
                threshold=np.array(self.threshold, dtype=np.float64),
            )

    @classmethod
    def load(
        cls, path: str | Path, provider: EmbeddingProvider | None = None
    ) -> FacetLinearHeadClassifier:
        """Load a head saved by :meth:`save`, validating the embedding dimension."""
        data = np.load(path)
        head = cls(
            str(data["facet"]),
            provider,
            c=float(data["c"]),
            threshold=float(data["threshold"]),
        )
        head._labels = [int(label) for label in data["labels"]]
        head._weights, head._bias = data["weights"], data["bias"]
        if head._weights.size:
            probe_dim = len(head.provider.embed(["dimension probe"])[0])
            if probe_dim != head._weights.shape[1]:
                raise ValueError(
                    f"embedding provider dim {probe_dim} != persisted head dim "
                    f"{head._weights.shape[1]}"
                )
        return head


@dataclass(frozen=True)
class HeadCalibration:
    """Out-of-fold gold result for a calibrated head threshold."""

    threshold: float
    target: float
    precision: float
    recall: float
    precision_lower_bound: float
    true_positives: int
    false_positives: int
    false_negatives: int
    eligible: bool


def _precision_lower_bound(
    accepted: np.ndarray, correct: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """5th-percentile bootstrap precision over items, one value per threshold column.

    ``accepted`` and ``correct`` are item-by-threshold boolean matrices. A resample that accepts
    nothing counts as precision 0, the conservative reading.
    """
    counts = rng.multinomial(len(accepted), np.full(len(accepted), 1 / len(accepted)), _BOOTSTRAPS)
    accepted_n = counts @ accepted
    true_n = counts @ (accepted & correct)
    precision = np.divide(
        true_n, accepted_n, out=np.zeros(true_n.shape, dtype=float), where=accepted_n > 0
    )
    return np.percentile(precision, 5, axis=0)


def _select_threshold(
    confidence: np.ndarray, correct: np.ndarray, *, target: float, rng: np.random.Generator
) -> float | None:
    """Lowest threshold (so highest recall) whose bootstrap precision lower bound meets ``target``."""
    accepted = confidence[:, None] >= _THRESHOLDS[None, :]
    bounds = _precision_lower_bound(accepted, np.repeat(correct[:, None], len(_THRESHOLDS), 1), rng)
    passing = np.flatnonzero((bounds >= target) & accepted.any(axis=0))
    return float(_THRESHOLDS[passing[0]]) if len(passing) else None


def calibrate_threshold(
    confidence: Sequence[float],
    correct: Sequence[bool],
    *,
    n_gold_labels: int,
    floor: float = 0.90,
) -> HeadCalibration:
    """Pick the head threshold whose out-of-fold precision lower bound reaches ``floor``.

    ``confidence[i]`` is the head's top-class probability for gold item ``i`` and ``correct[i]``
    whether that class is one of the item's gold concepts; ``n_gold_labels`` is the total number
    of gold concept labels (the recall denominator). Each of five folds picks its threshold on
    the other four and is scored on itself; the pooled out-of-fold predictions give the precision,
    recall and bootstrap lower bound reported. The in-sample selection target starts at ``floor``
    and rises until the out-of-fold lower bound reaches ``floor``: a target equal to the floor
    overfits the 241 items that chose it. The returned threshold is chosen on every gold item at
    the winning target. ``eligible`` is false when no target reaches the floor.
    """
    conf, ok = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=bool)
    order = np.random.default_rng(_SEED).permutation(len(conf))
    folds = np.array_split(order, _FOLDS)
    best: HeadCalibration | None = None
    for target in np.round(np.arange(floor, 1.0, 0.01), 2):
        rng = np.random.default_rng(_SEED)
        accepted = np.zeros(len(conf), dtype=bool)
        for held in folds:
            train = np.setdiff1d(order, held)
            chosen = _select_threshold(conf[train], ok[train], target=float(target), rng=rng)
            if chosen is not None:
                accepted[held] = conf[held] >= chosen
        true_positives = int((accepted & ok).sum())
        false_positives = int((accepted & ~ok).sum())
        bound = float(
            _precision_lower_bound(accepted[:, None], ok[:, None], np.random.default_rng(_SEED))[0]
        )
        threshold = _select_threshold(conf, ok, target=float(target), rng=rng)
        if threshold is None:
            continue
        result = HeadCalibration(
            threshold,
            float(target),
            true_positives / max(true_positives + false_positives, 1),
            true_positives / max(n_gold_labels, 1),
            bound,
            true_positives,
            false_positives,
            max(n_gold_labels - true_positives, 0),
            bound >= floor,
        )
        best = best or result
        if result.eligible:
            return result
    return best or HeadCalibration(1.0, 1.0, 0.0, 0.0, 0.0, 0, 0, n_gold_labels, False)
