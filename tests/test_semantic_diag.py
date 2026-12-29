"""Hermetic pure-stdlib unit tests for Phase B0.5 semantic diagnostics IR, counterbalanced MCQs & Tests A-H."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from webnovel_tl.semantic_diag import (
    BehavioralTriageOutcome,
    CURATED_DENSE20_SPECS,
    DiagnosticBottleneck,
    SemanticCheckCase,
    SemanticDiagVerificationError,
    build_context_aware_window_prompts,
    build_counterbalanced_mcq_variants,
    build_test_a_full_scene,
    build_test_b_mcq,
    build_test_c_open_qa,
    build_test_d_local_sentence,
    build_test_e_contextual_sentence,
    build_test_f_oracle_hint,
    build_test_g_self_detect,
    build_test_h_self_repair,
    classify_diagnostic_bottleneck,
    classify_failure_archetype,
    dump_semantic_cases_jsonl,
    extract_persistent_cases_from_b0,
    load_semantic_cases_jsonl,
    parse_mcq_letter,
    score_counterbalanced_mcq_consistency,
    split_korean_sentences,
    verify_semantic_case,
)


def test_split_korean_sentences_respects_quotes() -> None:
    text = (
        "“발을 내리라고 했지, 발을 들이라고는 안 했습니다.” "
        "대청의 대발 너머에서 여인의 낮은 목소리가 흘렀다. "
        "\"마감은 내일입니다.\" 사내는 고개를 숙였다."
    )
    sents = split_korean_sentences(text)
    assert len(sents) == 4
    assert sents[0].startswith("“발을 내리라고") and sents[0].endswith("습니다.”")
    assert sents[1].startswith("대청의 대발")
    assert sents[2] == '"마감은 내일입니다."'
    assert sents[3] == "사내는 고개를 숙였다."


@pytest.mark.parametrize(
    ("family", "check_text", "expected"),
    [
        ("wordplay_homonym", "said to lower blind not set foot inside", "backward_clue_homonym"),
        ("dropped_subject_coref", "Gender-neutral reference preserved for gallery owner", "fluency_fidelity_overwrite"),
        ("dropped_subject_coref", "Gallery owner's initial reference adds no unsupported gender", "fluency_fidelity_overwrite"),
        ("dropped_subject_coref", "Particle contrast: Chaerin locks Dohyeon inside studio", "entity_role_binding"),
        ("negation_scope_modality", "double negation: customer had indeed urged haste", "fluency_fidelity_overwrite"),
        ("nested_quotation", "Hostess denies draper's wife berated nephew", "entity_role_binding"),
        ("kinship_hierarchy", "deed is registered under brother's wife's name", "lexical_kinship_knowledge"),
        ("temporal_paradox_longclue", "placed before clerk closes door", "temporal_long_clue"),
    ],
)
def test_classify_failure_archetype_table(family: str, check_text: str, expected: str) -> None:
    assert classify_failure_archetype(family, check_text) == expected


@pytest.mark.parametrize(
    ("comp", "local", "full", "hint", "repair", "expected"),
    [
        (True, True, True, None, None, DiagnosticBottleneck.CONTROL_PASS),
        (False, False, False, False, False, DiagnosticBottleneck.MISSING_KNOWLEDGE),
        (True, False, False, None, None, DiagnosticBottleneck.KNOWLEDGE_TO_GENERATION),
        (True, True, False, None, None, DiagnosticBottleneck.CONTEXT_INTEGRATION),
        (True, True, False, True, False, DiagnosticBottleneck.AUTONOMOUS_DETECTION),
        (True, True, False, False, False, DiagnosticBottleneck.GENERATION_INTERFERENCE),
        (True, True, False, True, True, DiagnosticBottleneck.SINGLE_PASS_REVISION),
        (None, None, False, None, None, DiagnosticBottleneck.UNCLASSIFIED),
    ],
)
def test_diagnostic_bottleneck_truth_table(
    comp: bool | None,
    local: bool | None,
    full: bool,
    hint: bool | None,
    repair: bool | None,
    expected: DiagnosticBottleneck,
) -> None:
    assert (
        classify_diagnostic_bottleneck(
            comprehension_ok=comp, local_ok=local, full_ok=full, hint_ok=hint, repair_ok=repair
        )
        == expected
    )
    outcome = BehavioralTriageOutcome(
        case_id="h446_c01",
        test_a_full_pass=full,
        test_c_open_qa_pass=comp,
        test_e_contextual_local_pass=local,
        test_f_oracle_hint_pass=hint,
        test_h_self_repair_pass=repair,
    )
    assert outcome.diagnose() == expected


def test_semantic_case_ir_rejects_dangling_spaces_unverified_spans_and_mismatched_prefix() -> None:
    bad = SemanticCheckCase(
        case_id="h446_c01",
        scene_id="h446",
        family="wordplay_homonym",
        archetype="backward_clue_homonym",
        check_index=1,
        check_text="said to lower blind",
        is_persistent_failure=True,
        source_ko="“발을 내리라고 했지.” 대청의 대발 너머에서 목소리가 흘렀다.",
        target_sentence_ko="NOT IN SOURCE",
        target_sentence_verified=True,
        baseline_translation_off="“I told you to take your foot out.”",
        decision_prefix="“I told you to lower the ",  # P0 dangling space!
        correct_continuations=("blind",),
        wrong_continuations=("foot",),
        actual_failed_prefix="WRONG PREFIX",  # does not match baseline_translation_off!
        actual_correct_continuations=(" lower",),
        actual_wrong_continuations=(" take",),
    )
    violations = verify_semantic_case(bad)
    assert any("appear verbatim" in v for v in violations)
    assert any("trailing space" in v for v in violations)
    assert any("exact prefix of baseline_translation_off" in v for v in violations)


def test_semantic_case_ir_valid_roundtrip_and_curated_spec_hygiene() -> None:
    # Verify ALL curated Dense-20 specs satisfy P0 tokenization & MCQ diversity invariants!
    mcq_indices = set()
    for (sid, cidx), spec in CURATED_DENSE20_SPECS.items():
        for pk in ("decision_prefix", "actual_failed_prefix", "wrong_prefix", "corrected_prefix"):
            val = str(spec.get(pk, ""))
            assert not val.endswith(" "), f"{sid}_c{cidx:02d} {pk} ends with dangling space!"
        for ck in (
            "correct_continuations",
            "wrong_continuations",
            "actual_correct_continuations",
            "actual_wrong_continuations",
        ):
            for cand in spec.get(ck, ()):
                assert cand.startswith(" "), f"{sid}_c{cidx:02d} {ck} candidate {cand!r} must start with leading space!"
        assert spec.get("expected_ko_substring"), f"{sid}_c{cidx:02d} missing expected_ko_substring"
        if spec.get("mcq_correct_index") is not None:
            mcq_indices.add(int(spec["mcq_correct_index"]))
    # Ensure curated MCQs span all 4 positions (0, 1, 2, 3) rather than all 0!
    assert mcq_indices == {0, 1, 2, 3}

    good = SemanticCheckCase(
        case_id="h446_c01",
        scene_id="h446",
        family="wordplay_homonym",
        archetype="backward_clue_homonym",
        check_index=1,
        check_text="said to lower blind not set foot inside",
        is_persistent_failure=True,
        source_ko="“발을 내리라고 했지.” 대청의 대발 너머에서 목소리가 흘렀다.",
        target_sentence_ko="“발을 내리라고 했지.”",
        target_sentence_verified=True,
        baseline_translation_off="“I told you to take your foot out.”",
        oracle_hint="First 발 means bamboo blind.",
        wrong_hint="First 발 means foot.",
        mcq_question="What does the first 발 mean?",
        mcq_options=("Foot", "Bamboo blind"),
        mcq_correct_index=1,
        decision_prefix="“I told you to lower the",
        correct_continuations=(" blind", " bamboo blind"),
        wrong_continuations=(" foot", " claim"),
        actual_failed_prefix="“I told you to",
        actual_correct_continuations=(" lower the blind",),
        actual_wrong_continuations=(" take your foot",),
        wrong_prefix="“I told you to take your",
        corrected_prefix="“I told you to lower the bamboo",
        perturbed_sources=(("clue_frontloaded", "대발이 걸려 있었다. “발을 내리라고 했지.”"),),
    )
    assert good.has_mechanistic_probe_spec and good.has_actual_prefix_spec
    reloaded = load_semantic_cases_jsonl(dump_semantic_cases_jsonl([good]))
    assert reloaded == (good,)

    with pytest.raises(SemanticDiagVerificationError):
        load_semantic_cases_jsonl('{"type":"wrong"}\n')


def test_counterbalanced_mcq_eliminates_position_bias_and_prompt_leakage() -> None:
    src = "“발을 내리라고 했지.” 대청의 대발 너머에서 목소리가 흘렀다."
    opts = ("Foot", "Bamboo blind", "Claim", "Step")
    sys_p, usr_p = build_test_b_mcq(src, "What is the first 발?", opts)
    assert "e.g., A" not in usr_p
    assert "A, B, C, or D" in usr_p

    variants = build_counterbalanced_mcq_variants(src, "What is the first 발?", opts, correct_index=1)
    assert len(variants) == 4
    expected_letters = [v.expected_letter for v in variants]
    assert set(expected_letters) == {"A", "B", "C", "D"}
    for v in variants:
        assert v.options["ABCD".index(v.expected_letter)] == "Bamboo blind"

    # A model that always guesses "A" fails strict consistency AND triggers constant_letter_bias!
    always_a = score_counterbalanced_mcq_consistency(["A. Because...", "A.", "Answer: A", "(A) yes"], expected_letters)
    assert always_a["num_correct"] == 1
    assert not always_a["strict_consistent_pass"]
    assert always_a["constant_letter_bias"]

    # A genuinely knowledgeable model tracks the right option across all 4 shifts!
    consistent = score_counterbalanced_mcq_consistency(
        [f"{let}. Bamboo blind." for let in expected_letters], expected_letters
    )
    assert consistent["strict_consistent_pass"]
    assert not consistent["constant_letter_bias"]
    assert parse_mcq_letter("Answer: C. Correct.") == "C"


def test_tests_a_through_h_and_explicit_span_requirement() -> None:
    src = "“발을 내리라고 했지.” 대청의 대발 너머에서 목소리가 흘렀다. 사내가 한 걸음 물러섰다."
    sent = "“발을 내리라고 했지.”"
    with pytest.raises(ValueError):
        build_test_d_local_sentence("")
    with pytest.raises(ValueError):
        build_test_e_contextual_sentence(src, "   ")

    for sys_p, usr_p in (
        build_test_a_full_scene(src),
        build_test_b_mcq(src, "What is 발?", ("Blind", "Foot")),
        build_test_c_open_qa(src, "What is 발?"),
        build_test_d_local_sentence(sent),
        build_test_e_contextual_sentence(src, sent),
        build_test_f_oracle_hint(src, "발 = bamboo blind"),
        build_test_g_self_detect(src, "I told you to lower your foot."),
        build_test_h_self_repair(src, "I told you to lower your foot.", detected_issue="Wrong sense of 발"),
    ):
        assert sys_p.strip() and usr_p.strip()

    windows = build_context_aware_window_prompts(src, window_sentences=2, rolling_en_tail=("Previous line.",))
    assert len(windows) == 2
    assert src in windows[0][1] and src in windows[1][1]


def test_extract_persistent_cases_prioritizes_curated_controls_and_marks_uncurated_unverified(tmp_path: Path) -> None:
    suite = tmp_path / "suite.jsonl"
    suite.write_text(
        json.dumps(
            {
                "id": "h446",
                "family": "wordplay_homonym",
                "source": "“발을 내리라고 했지, 발을 들이라고는 안 했습니다.” 대청의 대발 너머에서 여인의 낮은 목소리가 흘렀다.",
                "checks": [
                    "said to lower blind not set foot inside",
                    "echo wordplay survives",
                    "woman speaks from behind hall bamboo blind",
                    "man steps back",
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    effects = tmp_path / "effects.json"
    effects.write_text(json.dumps({"h446": [2]}), encoding="utf-8")

    arms = ["a0", "a512", "a1024", "a2048", "a4096"]
    for kname in ("key_r1.jsonl", "key_r2.jsonl"):
        (tmp_path / kname).write_text(json.dumps({"id": "h446", "order": arms}) + "\n", encoding="utf-8")
    marks = [{"miss": [1, 2, 3]} for _ in arms]
    for rname in ("rev_r1.jsonl", "rev_r2.jsonl"):
        (tmp_path / rname).write_text(json.dumps({"id": "h446", "marks": marks}) + "\n", encoding="utf-8")

    cases = extract_persistent_cases_from_b0(
        suite_jsonl=suite,
        effects_json=effects,
        key_r1_jsonl=tmp_path / "key_r1.jsonl",
        key_r2_jsonl=tmp_path / "key_r2.jsonl",
        reviews_r1_jsonl=tmp_path / "rev_r1.jsonl",
        reviews_r2_jsonl=tmp_path / "rev_r2.jsonl",
        num_matched_controls=1,
        seed=7,
    )
    f_cur = next(c for c in cases if c.case_id == "h446_c01")
    f_uncur = next(c for c in cases if c.case_id == "h446_c03")
    ctrl = next(c for c in cases if not c.is_persistent_failure)
    assert f_cur.target_sentence_verified and "발을 내리라고" in f_cur.target_sentence_ko
    assert not f_uncur.target_sentence_verified and f_uncur.target_sentence_ko == ""
    assert ctrl.check_index == 4
