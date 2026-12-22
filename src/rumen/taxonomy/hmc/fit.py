"""Fit cleanlab-gated, per-facet HMC classifiers from T-16 bootstrap assignments."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy.orm import Session

from rumen.classifier.tier1_embedding import FacetHMCClassifier
from rumen.classifier.tier1_head import (
    FacetLinearHeadClassifier,
    HeadCalibration,
    calibrate_threshold,
)
from rumen.embeddings import EmbeddingProvider, embedder_identity, get_default_provider
from rumen.storage import SqlAlchemyCurationStore
from rumen.taxonomy.hmc.cleanlab_gate import CleanlabGateResult, gate_label_issues
from rumen.taxonomy.hmc.gold_eval import (
    GoldEvaluation,
    GoldExample,
    evaluate_gold_set,
    gold_examples_from_store,
)

if TYPE_CHECKING:
    from rumen.storage import CurationStore

logger = logging.getLogger(__name__)

_MANIFEST = "manifest.json"
SEED_METHODS = {"llm": "bootstrap:seed-llm", "rule": "bootstrap:seed-rule"}
MODELS = ("centroid", "head")


@dataclass(frozen=True)
class BootstrapExample:
    """A T-16 provenance-tagged label paired with the source text needed for HMC fitting."""

    key: str
    text: str
    concept_id: int
    confidence: float


@dataclass(frozen=True)
class FacetFitReport:
    """Fit/gate/evaluation result for one facet, including Tier-1 eligibility."""

    facet: str
    classifier: FacetHMCClassifier | FacetLinearHeadClassifier | None
    n_bootstrap: int
    n_after_gate: int
    n_excluded: int
    gold_evaluation: GoldEvaluation
    tier1_eligible: bool
    skipped: bool
    model: str = "centroid"
    calibration: HeadCalibration | None = None

    def assign_for_tier1(self, text: str, *, path_consistency_floor: float) -> dict[int, float]:
        """Return only auto-acceptable assignments; ineligible facets fall through to Tier-2."""
        if not self.tier1_eligible or self.classifier is None:
            return {}
        return self.classifier.assign(text, path_consistency_floor=path_consistency_floor)


def _validate_bundle_name(name: str, *, kind: str) -> None:
    """Require a single filename component on both POSIX and Windows."""
    if (
        not isinstance(name, str)
        or not name
        or name == "."
        or ".." in name
        or Path(name).name != name
        or any(character in name for character in ("/", "\\", ":", "\0"))
    ):
        raise ValueError(f"invalid HMC bundle {kind}: expected a single safe filename component")


def save_report_bundle(reports: dict[str, FacetFitReport], path: str | Path) -> None:
    """Persist one loadable HMC member per facet plus auditable fit/evaluation metadata."""
    for facet in reports:
        _validate_bundle_name(facet, kind="facet")
    bundle = Path(path)
    bundle.mkdir(parents=True, exist_ok=True)
    facets: dict[str, dict] = {}
    for facet, report in reports.items():
        member = None
        if report.classifier is not None:
            member = f"{facet}.npz"
            report.classifier.save(bundle / member)
        evaluation = report.gold_evaluation
        facets[facet] = {
            "member": member,
            "n_bootstrap": report.n_bootstrap,
            "n_after_gate": report.n_after_gate,
            "n_excluded": report.n_excluded,
            "tier1_eligible": report.tier1_eligible,
            "skipped": report.skipped,
            "model": report.model,
            "calibration": asdict(report.calibration) if report.calibration else None,
            "gold_evaluation": {
                "precision": evaluation.precision,
                "recall": evaluation.recall,
                "true_positives": evaluation.true_positives,
                "false_positives": evaluation.false_positives,
                "false_negatives": evaluation.false_negatives,
                "evaluated_count": evaluation.evaluated_count,
                "evaluated": evaluation.evaluated,
            },
        }
    fitted = next((r.classifier for r in reports.values() if r.classifier is not None), None)
    manifest = {"version": 1, "facets": facets}
    if fitted is not None:
        manifest["embedder"] = embedder_identity(fitted.provider)
    (bundle / _MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _require_matching_embedder(
    manifest: dict, provider: EmbeddingProvider, facet_data: dict
) -> None:
    """Refuse a bundle fitted under a different embedder than the one loading it.

    Every provider emits 384-dim vectors, so the dimension guard cannot catch a mix-up: the
    centroids would load and score garbage."""
    if not any(data.get("member") for data in facet_data.values()):
        return
    recorded = manifest.get("embedder")
    if recorded is None:
        raise ValueError(
            "HMC bundle manifest records no embedder; refit with `rumen fit-classifier`"
        )
    current = embedder_identity(provider)
    if recorded != current:
        raise ValueError(
            f"HMC bundle was fit with embedder {recorded} but is loaded with {current}; "
            "refit, or set tier1_embedder to match"
        )


def load_report_bundle(
    path: str | Path, *, provider: EmbeddingProvider | None = None
) -> dict[str, FacetFitReport] | None:
    """Load a bundle or return ``None`` when absent; malformed bundles raise ``ValueError``."""
    bundle = Path(path)
    manifest_path = bundle / _MANIFEST
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        facet_data = manifest["facets"]
        if manifest.get("version") != 1 or not isinstance(facet_data, dict):
            raise ValueError("unsupported HMC bundle manifest")
        _require_matching_embedder(manifest, provider or get_default_provider(), facet_data)
        reports: dict[str, FacetFitReport] = {}
        for facet, data in facet_data.items():
            evaluation = GoldEvaluation(facet, **data["gold_evaluation"])
            member = data.get("member")
            classifier = None
            model = data.get("model", "centroid")
            if model not in MODELS:
                raise ValueError(f"unknown HMC bundle model {model!r} for {facet}")
            if member is not None:
                _validate_bundle_name(member, kind="member")
                model_class = FacetLinearHeadClassifier if model == "head" else FacetHMCClassifier
                classifier = model_class.load(bundle / member, provider=provider)
                if classifier.facet != facet:
                    raise ValueError(f"HMC bundle member facet mismatch for {facet}")
            reports[facet] = FacetFitReport(
                facet,
                classifier,
                int(data["n_bootstrap"]),
                int(data["n_after_gate"]),
                int(data["n_excluded"]),
                evaluation,
                bool(data["tier1_eligible"]),
                bool(data["skipped"]),
                model,
                HeadCalibration(**data["calibration"]) if data.get("calibration") else None,
            )
        return reports
    except (KeyError, TypeError, json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"malformed HMC bundle {bundle}: {exc}") from exc


Gate = Callable[[list[int], np.ndarray], CleanlabGateResult]


def fit_facet(
    facet: str,
    bootstrap_examples: list[BootstrapExample],
    *,
    parents: dict[int, set[int]] | None = None,
    gold_examples: list[GoldExample] | None = None,
    provider: EmbeddingProvider | None = None,
    noise_fraction: float = 0.2,
    gold_precision_floor: float = 0.90,
    path_consistency_floor: float = 0.75,
    gate: Gate | None = None,
    model: str = "centroid",
) -> FacetFitReport:
    """Fit one facet after the real cleanlab gate and evaluate on held-out human labels.

    The cleanlab probabilities come from deterministic leave-one-out centroid scores.  This
    avoids asking cleanlab to judge a row using a centroid that includes that same row.
    """
    gold_examples = gold_examples or []
    empty_evaluation = GoldEvaluation(facet, None, None, 0, 0, 0, 0, False)
    if not bootstrap_examples:
        logger.error("Skipping HMC fit for facet %s: no bootstrap examples", facet)
        return FacetFitReport(facet, None, 0, 0, 0, empty_evaluation, False, True)

    active_provider = provider or get_default_provider()
    concept_ids = sorted({example.concept_id for example in bootstrap_examples})
    label_indices = {concept_id: index for index, concept_id in enumerate(concept_ids)}
    labels = [label_indices[example.concept_id] for example in bootstrap_examples]
    probabilities = _leave_one_out_probabilities(bootstrap_examples, active_provider)
    gate_result = (
        gate(labels, probabilities)
        if gate is not None
        else gate_label_issues(labels, probabilities, noise_fraction=noise_fraction)
    )
    kept = [bootstrap_examples[index] for index in gate_result.kept_indices]
    if not kept:
        logger.error(
            "Skipping HMC fit for facet %s: cleanlab flagged all %d bootstrap examples as noise",
            facet,
            len(bootstrap_examples),
        )
        return FacetFitReport(
            facet,
            None,
            len(bootstrap_examples),
            0,
            len(gate_result.excluded_indices),
            empty_evaluation,
            False,
            True,
        )

    if model not in MODELS:
        raise ValueError(f"unknown tier-1 model {model!r}; expected one of {MODELS}")
    if model == "head":
        return _fit_head(
            facet,
            kept,
            active_provider,
            gold_examples,
            gold_precision_floor,
            n_bootstrap=len(bootstrap_examples),
            n_excluded=len(gate_result.excluded_indices),
        )
    classifier = FacetHMCClassifier(facet, active_provider, parents=parents).fit(
        [(example.text, example.concept_id) for example in kept]
    )
    evaluation = evaluate_gold_set(
        classifier, gold_examples, path_consistency_floor=path_consistency_floor
    )
    tier1_eligible = bool(
        evaluation.evaluated
        and evaluation.precision is not None
        and evaluation.precision >= gold_precision_floor
    )
    return FacetFitReport(
        facet,
        classifier,
        len(bootstrap_examples),
        len(kept),
        len(gate_result.excluded_indices),
        evaluation,
        tier1_eligible,
        False,
    )


def _fit_head(
    facet: str,
    kept: list[BootstrapExample],
    provider: EmbeddingProvider,
    gold_examples: list[GoldExample],
    gold_precision_floor: float,
    *,
    n_bootstrap: int,
    n_excluded: int,
) -> FacetFitReport:
    """Fit the linear head, then set its threshold from out-of-fold gold precision.

    The head is eligible only when the pooled out-of-fold precision lower bound reaches the
    floor, and the report carries the out-of-fold figures, not in-sample ones.
    """
    head = FacetLinearHeadClassifier(facet, provider).fit(
        [(example.text, example.concept_id) for example in kept]
    )
    calibration = None
    evaluation = GoldEvaluation(facet, None, None, 0, 0, 0, 0, False)
    if gold_examples:
        probabilities = head.probabilities(
            np.asarray(provider.embed([g.text for g in gold_examples]))
        )
        top = [head.labels[index] for index in probabilities.argmax(axis=1)]
        calibration = calibrate_threshold(
            probabilities.max(axis=1),
            [concept in gold.concept_ids for concept, gold in zip(top, gold_examples, strict=True)],
            n_gold_labels=sum(len(gold.concept_ids) for gold in gold_examples),
            floor=gold_precision_floor,
        )
        head.threshold = calibration.threshold
        evaluation = GoldEvaluation(
            facet,
            calibration.precision,
            calibration.recall,
            calibration.true_positives,
            calibration.false_positives,
            calibration.false_negatives,
            len(gold_examples),
            True,
        )
    return FacetFitReport(
        facet,
        head,
        n_bootstrap,
        len(kept),
        n_excluded,
        evaluation,
        bool(calibration and calibration.eligible),
        False,
        "head",
        calibration,
    )


def fit_facet_from_session(
    session: Session,
    *,
    facet: str,
    provider: EmbeddingProvider | None = None,
    noise_fraction: float = 0.2,
    gold_precision_floor: float = 0.90,
    path_consistency_floor: float = 0.75,
    seed_existing: bool = False,
    provisional_gold_path: str | Path | None = None,
    teacher_file: str | Path | None = None,
    model: str = "centroid",
) -> FacetFitReport:
    return fit_facet_from_store(
        SqlAlchemyCurationStore(session),
        facet=facet,
        provider=provider,
        noise_fraction=noise_fraction,
        gold_precision_floor=gold_precision_floor,
        path_consistency_floor=path_consistency_floor,
        seed_existing=seed_existing,
        provisional_gold_path=provisional_gold_path,
        teacher_file=teacher_file,
        model=model,
    )


def fit_facet_from_store(
    store: CurationStore,
    *,
    facet: str,
    provider: EmbeddingProvider | None = None,
    noise_fraction: float = 0.2,
    gold_precision_floor: float = 0.90,
    path_consistency_floor: float = 0.75,
    seed_existing: bool = False,
    provisional_gold_path: str | Path | None = None,
    teacher_file: str | Path | None = None,
    model: str = "centroid",
) -> FacetFitReport:
    """Assemble a facet from ``item_concepts`` bootstrap rows and its gold rows."""
    gold_examples = gold_examples_from_store(
        store, facet=facet, provisional_path=provisional_gold_path
    )
    return fit_facet(
        facet,
        bootstrap_examples_from_store(
            store,
            facet=facet,
            seed_existing=seed_existing,
            exclude_items={e.item_key for e in gold_examples if e.item_key is not None},
            teacher_path=teacher_file,
        ),
        parents=store.training_facet_parents(facet),
        gold_examples=gold_examples,
        provider=provider,
        noise_fraction=noise_fraction,
        gold_precision_floor=gold_precision_floor,
        path_consistency_floor=path_consistency_floor,
        model=model,
    )


def fit_all_facets_from_session(
    session: Session,
    *,
    facets: Iterable[str] | None = None,
    provider: EmbeddingProvider | None = None,
    noise_fraction: float = 0.2,
    gold_precision_floor: float = 0.90,
    path_consistency_floor: float = 0.75,
    seed_existing: bool = False,
    provisional_gold_path: str | Path | None = None,
    teacher_file: str | Path | None = None,
    model: str = "centroid",
) -> dict[str, FacetFitReport]:
    return fit_all_facets_from_store(
        SqlAlchemyCurationStore(session),
        facets=facets,
        provider=provider,
        noise_fraction=noise_fraction,
        gold_precision_floor=gold_precision_floor,
        path_consistency_floor=path_consistency_floor,
        seed_existing=seed_existing,
        provisional_gold_path=provisional_gold_path,
        teacher_file=teacher_file,
        model=model,
    )


def fit_all_facets_from_store(
    store: CurationStore,
    *,
    facets: Iterable[str] | None = None,
    provider: EmbeddingProvider | None = None,
    noise_fraction: float = 0.2,
    gold_precision_floor: float = 0.90,
    path_consistency_floor: float = 0.75,
    seed_existing: bool = False,
    provisional_gold_path: str | Path | None = None,
    teacher_file: str | Path | None = None,
    model: str = "centroid",
) -> dict[str, FacetFitReport]:
    """Fit one classifier per requested/bootstrap-present facet."""
    if facets is None:
        facets = store.training_facets(seed_existing=seed_existing)
    return {
        facet: fit_facet_from_store(
            store,
            facet=facet,
            provider=provider,
            noise_fraction=noise_fraction,
            gold_precision_floor=gold_precision_floor,
            path_consistency_floor=path_consistency_floor,
            seed_existing=seed_existing,
            provisional_gold_path=provisional_gold_path,
            teacher_file=teacher_file,
            model=model,
        )
        for facet in sorted(set(facets))
    }


def load_bootstrap_examples(
    session: Session,
    *,
    facet: str,
    seed_existing: bool = False,
    exclude_items: set[tuple[str, int]] | frozenset[tuple[str, int]] = frozenset(),
    teacher_path: str | Path | None = None,
) -> list[BootstrapExample]:
    return bootstrap_examples_from_store(
        SqlAlchemyCurationStore(session),
        facet=facet,
        seed_existing=seed_existing,
        exclude_items=exclude_items,
        teacher_path=teacher_path,
    )


def bootstrap_examples_from_store(
    store: CurationStore,
    *,
    facet: str,
    seed_existing: bool = False,
    exclude_items: set[tuple[str, int]] | frozenset[tuple[str, int]] = frozenset(),
    teacher_path: str | Path | None = None,
) -> list[BootstrapExample]:
    """Read T-16 ``bootstrap:`` assignments, plus (when asked) the existing ``llm``/``rule`` rows.

    Seeded rows are read in place under the distinct methods in ``SEED_METHODS``; the stored
    rows keep their production method so the cascade still reclassifies them. Items in
    ``exclude_items`` (the gold set) are never trained on.
    """
    examples = store.training_bootstrap_examples(
        facet, seed_existing=seed_existing, exclude_items=exclude_items
    )
    if teacher_path is not None:
        examples.extend(
            teacher_examples_from_store(store, teacher_path, facet=facet, exclude=exclude_items)
        )
    return examples


def load_teacher_examples(
    session: Session,
    path: str | Path,
    *,
    facet: str,
    exclude: set[tuple[str, int]] | frozenset[tuple[str, int]] = frozenset(),
) -> list[BootstrapExample]:
    return teacher_examples_from_store(
        SqlAlchemyCurationStore(session), path, facet=facet, exclude=exclude
    )


def teacher_examples_from_store(
    store: CurationStore,
    path: str | Path,
    *,
    facet: str,
    exclude: set[tuple[str, int]] | frozenset[tuple[str, int]] = frozenset(),
) -> list[BootstrapExample]:
    selected = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["item_table"], int(row["item_id"]))
        if row["facet"] == facet and key not in exclude:
            selected.append((key, row))
    texts = store.training_item_texts([key for key, _ in selected])
    return [
        BootstrapExample(
            f"{key[0]}:{key[1]}:{row['concept_id']}",
            texts[key],
            int(row["concept_id"]),
            float(row["confidence"]),
        )
        for key, row in selected
        if key in texts
    ]


def load_facet_parents(session: Session, *, facet: str) -> dict[int, set[int]]:
    return SqlAlchemyCurationStore(session).training_facet_parents(facet)


def _leave_one_out_probabilities(
    examples: list[BootstrapExample], provider: EmbeddingProvider
) -> np.ndarray:
    """Generate cleanlab's class probabilities without training a row on itself."""
    labels = sorted({example.concept_id for example in examples})
    vectors = provider.embed([example.text for example in examples])
    probabilities = np.zeros((len(examples), len(labels)), dtype=np.float64)
    for index, vector in enumerate(vectors):
        centroids: list[np.ndarray] = []
        for concept_id in labels:
            peer_indices = [
                peer_index
                for peer_index, example in enumerate(examples)
                if example.concept_id == concept_id and peer_index != index
            ]
            if not peer_indices:
                peer_indices = [
                    peer_index
                    for peer_index, example in enumerate(examples)
                    if example.concept_id == concept_id
                ]
            centroid = np.mean(vectors[peer_indices], axis=0)
            norm = float(np.linalg.norm(centroid))
            centroids.append(centroid / norm if norm else centroid)
        similarities = np.asarray(centroids) @ vector
        logits = similarities - np.max(similarities)
        weights = np.exp(logits)
        probabilities[index] = weights / np.sum(weights)
    return probabilities
