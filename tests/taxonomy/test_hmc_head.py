"""The linear-head bundle model, fitted, gated on gold, saved and reloaded."""

from __future__ import annotations

from rumen.embeddings import HashingEmbeddingProvider
from rumen.taxonomy.hmc.cleanlab_gate import CleanlabGateResult
from rumen.taxonomy.hmc.fit import (
    BootstrapExample,
    fit_facet,
    load_report_bundle,
    save_report_bundle,
)
from rumen.taxonomy.hmc.gold_eval import GoldExample

_WORDS = {1: "rocket orbit launch", 2: "garden soil compost", 3: "violin sonata concerto"}


def _examples() -> list[BootstrapExample]:
    return [
        BootstrapExample(f"{concept}-{n}", f"{words} note {n}", concept, 0.9)
        for concept, words in _WORDS.items()
        for n in range(20)
    ]


def _gold(*, swap: bool) -> list[GoldExample]:
    """Thirty gold items; ``swap`` labels half of them with a concept the text is not about."""
    return [
        GoldExample(
            f"{words} gold {n}",
            frozenset({concept % 3 + 1 if swap and n % 2 else concept}),
            ("feed_items", concept * 100 + n),
        )
        for concept, words in _WORDS.items()
        for n in range(10)
    ]


def _fit(gold: list[GoldExample]):
    return fit_facet(
        "topic",
        _examples(),
        gold_examples=gold,
        provider=HashingEmbeddingProvider(),
        gate=lambda _labels, _probabilities: CleanlabGateResult(tuple(range(60)), ()),
        model="head",
    )


def test_given_head_fit_with_clean_gold_when_bundle_reloaded_then_it_classifies_and_records_gate(
    tmp_path,
) -> None:
    report = _fit(_gold(swap=False))
    save_report_bundle({"topic": report}, tmp_path / "bundle")

    reloaded = load_report_bundle(tmp_path / "bundle", provider=HashingEmbeddingProvider())["topic"]

    assert reloaded.model == "head"
    assert reloaded.tier1_eligible is True
    assert reloaded.calibration.precision_lower_bound >= 0.90
    assert reloaded.assign_for_tier1("rocket orbit launch", path_consistency_floor=0.75).keys() == {
        1
    }
    assert reloaded.classifier.threshold == reloaded.calibration.threshold


def test_given_head_fit_with_mislabelled_gold_when_bundle_reloaded_then_tier1_declines_every_item(
    tmp_path,
) -> None:
    report = _fit(_gold(swap=True))
    save_report_bundle({"topic": report}, tmp_path / "bundle")

    reloaded = load_report_bundle(tmp_path / "bundle", provider=HashingEmbeddingProvider())["topic"]

    assert reloaded.tier1_eligible is False
    assert reloaded.assign_for_tier1("rocket orbit launch", path_consistency_floor=0.75) == {}
