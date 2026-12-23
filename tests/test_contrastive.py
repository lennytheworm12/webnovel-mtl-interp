"""Unit tests for webnovel_tl.contrastive and scripts/build_contrastive_pairs.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from webnovel_tl.contrastive import (
    ContrastivePair,
    ContrastiveSplit,
    ContrastiveVerificationError,
    MatchedGoodSeed,
    SubFactor,
    assert_no_contrastive_eval_leakage,
    assert_valid_contrastive_dataset,
    build_bad_counterpart_messages,
    check_no_contrastive_eval_leakage,
    dump_contrastive_jsonl,
    extract_curated_pairs_from_document,
    extract_good_seeds_from_sft_jsonl,
    load_contrastive_jsonl,
    stratified_train_eval_split,
    verify_contrastive_pair,
)
from webnovel_tl.ir import ComparisonDocument, SegmentPair, SourceLang, load_jsonl

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import build_contrastive_pairs as pair_builder  # noqa: E402


def _make_pair(
    pair_id: str,
    *,
    split: ContrastiveSplit = ContrastiveSplit.PROBE_TRAIN,
    sub_factor: SubFactor = SubFactor.IDIOM_CALQUE,
    raw_ko: str = "돌다리도 두들겨 보고 건너라고들 하지만 망설일 틈이 없었다.",
    bad_en: str = "They say knock on a stone bridge and cross, yet there was no gap to hesitate.",
    good_en: str = "People say to look before you leap, yet he had no time left to hesitate.",
) -> ContrastivePair:
    return ContrastivePair(
        pair_id=pair_id,
        split=split,
        sub_factor=sub_factor,
        source="unit_test",
        raw_ko=raw_ko,
        bad_en=bad_en,
        good_en=good_en,
    )


def test_contrastive_pair_verification_and_length_balance() -> None:
    good = _make_pair("p:001")
    assert verify_contrastive_pair(good) == []

    # Identical bad/good must be rejected.
    same = _make_pair("p:002", bad_en="Exact same sentence.", good_en="exact same sentence.")
    assert any("must differ" in v for v in verify_contrastive_pair(same))

    # Severe length mismatch must be rejected (prevents probe length cheating).
    short_bad = _make_pair(
        "p:003",
        bad_en="Short.",
        good_en="This natural literary sentence is far longer than the truncated bad line.",
    )
    assert any("length ratio" in v for v in verify_contrastive_pair(short_bad))


def test_cross_split_overlap_and_eval_leakage_rejected() -> None:
    shared_ko = "장대비가 기와지붕을 요란하게 두드리는 깊은 밤이었다."
    p_train = _make_pair("p:1", split=ContrastiveSplit.PROBE_TRAIN, raw_ko=shared_ko)
    p_eval = _make_pair("p:2", split=ContrastiveSplit.PROBE_EVAL, raw_ko=shared_ko)
    with pytest.raises(ContrastiveVerificationError, match="overlap between probe_train and probe_eval"):
        assert_valid_contrastive_dataset([p_train, p_eval])

    eval_doc = ComparisonDocument(
        case_id="eval_bench_v1",
        source_lang=SourceLang.KO,
        segments=(
            SegmentPair(index=0, raw=shared_ko),
            SegmentPair(index=1, raw="완전히 다른 평가용 문장입니다. 여기에는 겹침이 없습니다."),
        ),
    )
    leaks = check_no_contrastive_eval_leakage([p_train], [eval_doc])
    assert len(leaks) == 1
    assert "eval_bench_v1" in leaks[0]

    # Substring containment also flagged.
    p_sub = _make_pair(
        "p:3",
        raw_ko="어둠 속에서 " + shared_ko + " 조용히 번개가 쳤다.",
    )
    with pytest.raises(ContrastiveVerificationError, match="substring overlap"):
        assert_no_contrastive_eval_leakage([p_sub], [eval_doc])


def test_stratified_split_and_jsonl_roundtrip() -> None:
    pairs = []
    for idx in range(10):
        for sf in (SubFactor.IDIOM_CALQUE, SubFactor.DIALOGUE_HONORIFIC, SubFactor.SYNTAX_RHYTHM):
            pairs.append(
                _make_pair(
                    f"{sf.value}:{idx}",
                    sub_factor=sf,
                    raw_ko=f"고유한 한국어 테스트 문장 번호 {sf.value} {idx}번입니다.",
                )
            )
    split_pairs = stratified_train_eval_split(pairs, eval_ratio=0.2, seed=7)
    assert len(split_pairs) == 30
    assert sum(1 for p in split_pairs if p.split == ContrastiveSplit.PROBE_EVAL) == 6
    assert sum(1 for p in split_pairs if p.split == ContrastiveSplit.PROBE_TRAIN) == 24

    dumped = dump_contrastive_jsonl(split_pairs)
    reloaded = load_contrastive_jsonl(dumped)
    assert reloaded == split_pairs


def test_extract_curated_seed_v1_has_zero_leakage_against_public_benchmarks() -> None:
    seed_doc = load_jsonl(
        (_REPO_ROOT / "benchmarks" / "ko_webnovel_train_seed.jsonl").read_text(encoding="utf-8-sig")
    )
    stress_doc = load_jsonl(
        (_REPO_ROOT / "benchmarks" / "ko_webnovel_stress.jsonl").read_text(encoding="utf-8-sig")
    )
    cont_doc = load_jsonl(
        (_REPO_ROOT / "benchmarks" / "ko_long_context_continuity.jsonl").read_text(
            encoding="utf-8-sig"
        )
    )
    extracted = extract_curated_pairs_from_document(seed_doc)
    assert len(extracted) >= 30
    split_pairs = stratified_train_eval_split(extracted, eval_ratio=0.2, seed=42)
    assert_no_contrastive_eval_leakage(split_pairs, [stress_doc, cont_doc])


def test_extract_good_seeds_from_sft_jsonl_and_synthesize_batches() -> None:
    record = {
        "example_id": "ex_001",
        "source": "v9_general_pi_idiom_prose",
        "paragraph_count": 2,
        "user_prompt": (
            "Genre: fiction\n\nSource Paragraphs:\n"
            "[1] 그는 호랑이도 제 말 하면 온다며 씁쓸하게 웃었다.\n"
            "[2] 산 너머로 붉은 노을이 천천히 가라앉고 있었다."
        ),
        "assistant_response": (
            "[1] Speak of the devil, he muttered with a wry smile.\n"
            "[2] Beyond the ridge, the crimson sunset sank slowly out of sight."
        ),
    }
    seeds = extract_good_seeds_from_sft_jsonl(
        json.dumps(record, ensure_ascii=False) + "\n",
        source_to_subfactor={"v9_general_pi_idiom_prose": SubFactor.IDIOM_CALQUE},
    )
    assert len(seeds) == 2
    assert seeds[0].sub_factor == SubFactor.IDIOM_CALQUE

    sys_p, user_p = build_bad_counterpart_messages(seeds, sub_factor=SubFactor.IDIOM_CALQUE)
    assert "idiom_calque" in user_p
    assert "[1] through [2]" in sys_p

    class _FakeBackend:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            return (
                "[1] He laughed bitterly saying even a tiger comes if you speak of it.\n"
                "[2] Over the mountain, the red evening glow was slowly sinking down."
            )

    synthesized = pair_builder.synthesize_matched_pairs(
        seeds,
        _FakeBackend(),
        sub_factor=SubFactor.IDIOM_CALQUE,
        batch_size=10,
    )
    assert len(synthesized) == 2
    assert synthesized[0].sub_factor == SubFactor.IDIOM_CALQUE
    assert_valid_contrastive_dataset(synthesized)
