"""Phase B0.5 Semantic Error Localization IR, Behavioral Triage (Tests A-H), and Procedural Builders.

Pure-stdlib module (zero PyTorch / ML imports) providing:
1. Verified JSONL intermediate representation ``SemanticCheckCase`` capturing persistent
   semantic translation failures alongside matched passed controls, with:
   - Explicit ``target_sentence_verified`` evidence-span gating (no heuristic sentence guessing!),
   - Canonical SentencePiece-safe whitespace boundaries (no dangling trailing space on prefixes;
     leading spaces live inside continuation candidates),
   - Three prefix conditions: neutral controlled prefix (``decision_prefix``), exact verbatim
     failed generation trajectory (``actual_failed_prefix`` + actual continuations), and
     committed wrong/corrected alternative prefixes (``wrong_prefix`` / ``corrected_prefix``).
2. Counterbalanced MCQ permutation builders & consistency scoring (eliminating option-letter bias).
3. Deterministic ``classify_failure_archetype`` and ``classify_diagnostic_bottleneck``.
4. Pure prompt builders for Behavioral Tests A-H and context-aware windowed translation.
5. Read-only extractor ``extract_persistent_cases_from_b0`` producing 36 persistent semantic
   failures + 12 matched passed controls (including curated mechanistic specs for BOTH
   persistent failures and matched passed controls on the exact same scenes!).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import random
import re
from typing import Any, Literal, Sequence

FailureArchetype = Literal[
    "backward_clue_homonym",
    "fluency_fidelity_overwrite",
    "entity_role_binding",
    "lexical_kinship_knowledge",
    "temporal_long_clue",
    "other",
]

VALID_ARCHETYPES: tuple[FailureArchetype, ...] = (
    "backward_clue_homonym",
    "fluency_fidelity_overwrite",
    "entity_role_binding",
    "lexical_kinship_knowledge",
    "temporal_long_clue",
    "other",
)


class DiagnosticBottleneck(str, Enum):
    """Typed diagnosis from the Behavioral Comprehension-vs-Execution truth table."""

    MISSING_KNOWLEDGE = "missing_knowledge"
    KNOWLEDGE_TO_GENERATION = "knowledge_to_generation"
    CONTEXT_INTEGRATION = "context_integration"
    AUTONOMOUS_DETECTION = "autonomous_detection"
    GENERATION_INTERFERENCE = "generation_interference"
    SINGLE_PASS_REVISION = "single_pass_revision"
    CONTROL_PASS = "control_pass"
    UNCLASSIFIED = "unclassified"


class SemanticDiagVerificationError(ValueError):
    """Raised when a Phase B0.5 diagnostic IR artifact violates invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Semantic diagnostic IR verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def classify_failure_archetype(family: str, check_text: str) -> FailureArchetype:
    """Deterministically group a semantic failure into one of the primary mechanistic archetypes."""
    fam = family.strip().lower()
    txt = check_text.strip().lower()
    if fam in ("wordplay_homonym", "idiom_literal_double"):
        return "backward_clue_homonym"
    if fam == "negation_scope_modality":
        return "fluency_fidelity_overwrite"
    if fam == "dropped_subject_coref" and any(
        kw in txt
        for kw in ("gender-neutral", "unsupported gender", "gender remains", "gender stays", "unspecified")
    ):
        return "fluency_fidelity_overwrite"
    if fam in ("nested_quotation", "dropped_subject_coref"):
        return "entity_role_binding"
    if fam in ("kinship_hierarchy", "honorific_register", "arithmetic_counters_ledger"):
        return "lexical_kinship_knowledge"
    if fam == "temporal_paradox_longclue":
        return "temporal_long_clue"
    return "other"


def split_korean_sentences(text: str) -> tuple[str, ...]:
    """Split a Korean narrative scene into sentences while respecting quoted dialogue boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return ()
    sentences: list[str] = []
    buf: list[str] = []
    in_curly_quote = False
    in_straight_quote = False
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        buf.append(ch)
        if ch == "\u201c":  # “
            in_curly_quote = True
        elif ch == "\u201d":  # ”
            in_curly_quote = False
            prev_nonspace = "".join(buf[:-1]).rstrip()
            if prev_nonspace and prev_nonspace[-1] in ".?!":
                nxt = cleaned[i + 1 : i + 2]
                if not nxt or nxt.isspace():
                    sent = "".join(buf).strip()
                    if sent:
                        sentences.append(sent)
                    buf = []
        elif ch == '"':
            if not in_straight_quote:
                in_straight_quote = True
            else:
                in_straight_quote = False
                prev_nonspace = "".join(buf[:-1]).rstrip()
                if prev_nonspace and prev_nonspace[-1] in ".?!":
                    nxt = cleaned[i + 1 : i + 2]
                    if not nxt or nxt.isspace():
                        sent = "".join(buf).strip()
                        if sent:
                            sentences.append(sent)
                        buf = []
        elif ch in ".?!" and not in_curly_quote and not in_straight_quote:
            nxt = cleaned[i + 1 : i + 2]
            if not nxt or nxt.isspace():
                sent = "".join(buf).strip()
                if sent:
                    sentences.append(sent)
                buf = []
        elif ch == "\n" and not in_curly_quote and not in_straight_quote:
            sent = "".join(buf).strip()
            if sent:
                sentences.append(sent)
            buf = []
        i += 1
    rem = "".join(buf).strip()
    if rem:
        sentences.append(rem)
    return tuple(sentences)


@dataclass(frozen=True)
class SemanticCheckCase:
    """Verified JSONL IR for one semantic check under Phase B0.5 comprehension-vs-execution study."""

    case_id: str
    scene_id: str
    family: str
    archetype: FailureArchetype
    check_index: int
    check_text: str
    is_persistent_failure: bool
    source_ko: str
    target_sentence_ko: str = ""
    target_sentence_verified: bool = False
    baseline_translation_off: str = ""
    oracle_hint: str = ""
    wrong_hint: str = ""
    mcq_question: str = ""
    mcq_options: tuple[str, ...] = ()
    mcq_correct_index: int | None = None
    # Condition 1: Neutral controlled prefix (NO trailing space; leading space lives in continuations!)
    decision_prefix: str = ""
    correct_continuations: tuple[str, ...] = ()
    wrong_continuations: tuple[str, ...] = ()
    # Condition 2: Exact verbatim prefix from saved OFF-mode translation right before the fork!
    actual_failed_prefix: str = ""
    actual_correct_continuations: tuple[str, ...] = ()
    actual_wrong_continuations: tuple[str, ...] = ()
    # Condition 3: Committed wrong vs. corrected alternative English prefixes
    wrong_prefix: str = ""
    corrected_prefix: str = ""
    perturbed_sources: tuple[tuple[str, str], ...] = ()
    metadata: tuple[tuple[str, str], ...] = ()

    @property
    def has_mechanistic_probe_spec(self) -> bool:
        return bool(self.decision_prefix and self.correct_continuations and self.wrong_continuations)

    @property
    def has_actual_prefix_spec(self) -> bool:
        return bool(
            self.actual_failed_prefix
            and self.actual_correct_continuations
            and self.actual_wrong_continuations
        )

    def to_dict(self) -> dict[str, Any]:
        assert_valid_semantic_case(self)
        return {
            "type": "semantic_check_case",
            "case_id": self.case_id,
            "scene_id": self.scene_id,
            "family": self.family,
            "archetype": self.archetype,
            "check_index": self.check_index,
            "check_text": self.check_text,
            "is_persistent_failure": bool(self.is_persistent_failure),
            "source_ko": self.source_ko,
            "target_sentence_ko": self.target_sentence_ko,
            "target_sentence_verified": bool(self.target_sentence_verified),
            "baseline_translation_off": self.baseline_translation_off,
            "oracle_hint": self.oracle_hint,
            "wrong_hint": self.wrong_hint,
            "mcq_question": self.mcq_question,
            "mcq_options": list(self.mcq_options),
            "mcq_correct_index": self.mcq_correct_index,
            "decision_prefix": self.decision_prefix,
            "correct_continuations": list(self.correct_continuations),
            "wrong_continuations": list(self.wrong_continuations),
            "actual_failed_prefix": self.actual_failed_prefix,
            "actual_correct_continuations": list(self.actual_correct_continuations),
            "actual_wrong_continuations": list(self.actual_wrong_continuations),
            "wrong_prefix": self.wrong_prefix,
            "corrected_prefix": self.corrected_prefix,
            "perturbed_sources": dict(self.perturbed_sources),
            "metadata": dict(sorted(self.metadata)),
        }


def _check_canonical_prefix_pair(
    prefix_name: str,
    prefix: str,
    correct: Sequence[str],
    wrong: Sequence[str],
    violations: list[str],
) -> None:
    if bool(correct) != bool(wrong):
        violations.append(f"{prefix_name}: correct and wrong continuations must both be set or both empty")
    if correct and any(not c for c in correct):
        violations.append(f"{prefix_name}: correct continuations must not contain empty strings")
    if wrong and any(not w for w in wrong):
        violations.append(f"{prefix_name}: wrong continuations must not contain empty strings")
    if correct and set(correct) & set(wrong):
        violations.append(f"{prefix_name}: correct and wrong continuations must be disjoint")
    # Guard against SentencePiece dangling-space bug (prefix ending in ' ' + space-less continuation).
    if prefix.endswith(" "):
        violations.append(
            f"{prefix_name} must not end with a trailing space ({prefix[-16:]!r}); "
            "move leading space into continuation candidates for canonical Gemma tokenization"
        )


def verify_semantic_case(case: SemanticCheckCase) -> list[str]:
    """Verify structural, evidence-span, and tokenization-boundary invariants of a SemanticCheckCase."""
    violations: list[str] = []
    if not case.case_id.strip():
        violations.append("case_id must be non-empty")
    if not case.scene_id.strip():
        violations.append("scene_id must be non-empty")
    if not case.family.strip():
        violations.append("family must be non-empty")
    if case.archetype not in VALID_ARCHETYPES:
        violations.append(f"Invalid archetype {case.archetype!r}")
    if case.check_index < 1:
        violations.append(f"check_index must be >= 1, got {case.check_index}")
    if not case.check_text.strip():
        violations.append("check_text must be non-empty")
    if not case.source_ko.strip():
        violations.append("source_ko must be non-empty")
    if case.target_sentence_verified:
        if not case.target_sentence_ko.strip():
            violations.append("target_sentence_ko must be non-empty when target_sentence_verified=True")
        elif case.target_sentence_ko.strip() not in case.source_ko:
            violations.append(
                f"Verified target_sentence_ko ({case.target_sentence_ko[:40]!r}) must appear verbatim in source_ko"
            )
    if case.mcq_options:
        if len(case.mcq_options) < 2:
            violations.append("mcq_options must have >= 2 choices when provided")
        if case.mcq_correct_index is None or not (0 <= case.mcq_correct_index < len(case.mcq_options)):
            violations.append(
                f"mcq_correct_index={case.mcq_correct_index!r} out of range for {len(case.mcq_options)} options"
            )
    elif case.mcq_correct_index is not None:
        violations.append("mcq_correct_index set without mcq_options")

    _check_canonical_prefix_pair(
        "decision_prefix", case.decision_prefix, case.correct_continuations, case.wrong_continuations, violations
    )
    _check_canonical_prefix_pair(
        "actual_failed_prefix",
        case.actual_failed_prefix,
        case.actual_correct_continuations,
        case.actual_wrong_continuations,
        violations,
    )
    for alt_name, alt_val in (("wrong_prefix", case.wrong_prefix), ("corrected_prefix", case.corrected_prefix)):
        if alt_val.endswith(" "):
            violations.append(f"{alt_name} must not end with a trailing space")
    if case.actual_failed_prefix and case.baseline_translation_off:
        if not case.baseline_translation_off.startswith(case.actual_failed_prefix):
            violations.append(
                f"actual_failed_prefix must be an exact prefix of baseline_translation_off for {case.case_id}"
            )
    return violations


def assert_valid_semantic_case(case: SemanticCheckCase) -> None:
    violations = verify_semantic_case(case)
    if violations:
        raise SemanticDiagVerificationError(violations)


def dump_semantic_cases_jsonl(cases: Sequence[SemanticCheckCase]) -> str:
    """Serialize verified SemanticCheckCase records to canonical UTF-8 JSONL."""
    lines = [json.dumps(c.to_dict(), ensure_ascii=False) for c in cases]
    return ("\n".join(lines) + "\n") if lines else ""


def load_semantic_cases_jsonl(text: str) -> tuple[SemanticCheckCase, ...]:
    """Parse and verify SemanticCheckCase records from JSONL text."""
    out: list[SemanticCheckCase] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        if not isinstance(raw, dict) or raw.get("type") != "semantic_check_case":
            raise SemanticDiagVerificationError(
                [f"Line {line_no}: expected JSON object with type='semantic_check_case'"]
            )
        pert_raw = raw.get("perturbed_sources", {})
        pert = (
            tuple((str(k), str(v)) for k, v in pert_raw.items())
            if isinstance(pert_raw, dict)
            else ()
        )
        meta_raw = raw.get("metadata", {})
        meta = (
            tuple(sorted((str(k), str(v)) for k, v in meta_raw.items()))
            if isinstance(meta_raw, dict)
            else ()
        )
        case = SemanticCheckCase(
            case_id=str(raw["case_id"]),
            scene_id=str(raw["scene_id"]),
            family=str(raw["family"]),
            archetype=str(raw["archetype"]),  # type: ignore[arg-type]
            check_index=int(raw["check_index"]),
            check_text=str(raw["check_text"]),
            is_persistent_failure=bool(raw["is_persistent_failure"]),
            source_ko=str(raw["source_ko"]),
            target_sentence_ko=str(raw.get("target_sentence_ko", "")),
            target_sentence_verified=bool(raw.get("target_sentence_verified", False)),
            baseline_translation_off=str(raw.get("baseline_translation_off", "")),
            oracle_hint=str(raw.get("oracle_hint", "")),
            wrong_hint=str(raw.get("wrong_hint", "")),
            mcq_question=str(raw.get("mcq_question", "")),
            mcq_options=tuple(str(x) for x in raw.get("mcq_options", ())),
            mcq_correct_index=(
                int(raw["mcq_correct_index"]) if raw.get("mcq_correct_index") is not None else None
            ),
            decision_prefix=str(raw.get("decision_prefix", "")),
            correct_continuations=tuple(str(x) for x in raw.get("correct_continuations", ())),
            wrong_continuations=tuple(str(x) for x in raw.get("wrong_continuations", ())),
            actual_failed_prefix=str(raw.get("actual_failed_prefix", "")),
            actual_correct_continuations=tuple(str(x) for x in raw.get("actual_correct_continuations", ())),
            actual_wrong_continuations=tuple(str(x) for x in raw.get("actual_wrong_continuations", ())),
            wrong_prefix=str(raw.get("wrong_prefix", "")),
            corrected_prefix=str(raw.get("corrected_prefix", "")),
            perturbed_sources=pert,
            metadata=meta,
        )
        assert_valid_semantic_case(case)
        out.append(case)
    return tuple(out)


# ---------------------------------------------------------------------------
# Behavioral Diagnostic Truth Table (Tests A-H)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BehavioralTriageOutcome:
    """Scored outcome across Tests A-H for a single SemanticCheckCase."""

    case_id: str
    test_a_full_pass: bool
    test_b_mcq_pass: bool | None = None
    test_c_open_qa_pass: bool | None = None
    test_d_local_pass: bool | None = None
    test_e_contextual_local_pass: bool | None = None
    test_f_oracle_hint_pass: bool | None = None
    test_g_self_detect_pass: bool | None = None
    test_h_self_repair_pass: bool | None = None

    @property
    def comprehension_ok(self) -> bool | None:
        if self.test_c_open_qa_pass is not None:
            return self.test_c_open_qa_pass
        return self.test_b_mcq_pass

    @property
    def local_translation_ok(self) -> bool | None:
        if self.test_e_contextual_local_pass is not None:
            return self.test_e_contextual_local_pass
        return self.test_d_local_pass

    def diagnose(self) -> DiagnosticBottleneck:
        return classify_diagnostic_bottleneck(
            comprehension_ok=self.comprehension_ok,
            local_ok=self.local_translation_ok,
            full_ok=self.test_a_full_pass,
            hint_ok=self.test_f_oracle_hint_pass,
            repair_ok=self.test_h_self_repair_pass,
        )


def classify_diagnostic_bottleneck(
    *,
    comprehension_ok: bool | None,
    local_ok: bool | None,
    full_ok: bool,
    hint_ok: bool | None = None,
    repair_ok: bool | None = None,
) -> DiagnosticBottleneck:
    """Map behavioral test pass/fail flags to the exact Phase B0.5 bottleneck category."""
    if full_ok:
        return DiagnosticBottleneck.CONTROL_PASS
    if comprehension_ok is False:
        return DiagnosticBottleneck.MISSING_KNOWLEDGE
    if comprehension_ok is True:
        if local_ok is False:
            if hint_ok is False:
                return DiagnosticBottleneck.GENERATION_INTERFERENCE
            return DiagnosticBottleneck.KNOWLEDGE_TO_GENERATION
        if local_ok is True:
            if repair_ok is True:
                return DiagnosticBottleneck.SINGLE_PASS_REVISION
            if hint_ok is True:
                return DiagnosticBottleneck.AUTONOMOUS_DETECTION
            if hint_ok is False:
                return DiagnosticBottleneck.GENERATION_INTERFERENCE
            return DiagnosticBottleneck.CONTEXT_INTEGRATION
        if hint_ok is True:
            return DiagnosticBottleneck.AUTONOMOUS_DETECTION
        if hint_ok is False:
            return DiagnosticBottleneck.GENERATION_INTERFERENCE
    return DiagnosticBottleneck.UNCLASSIFIED


# ---------------------------------------------------------------------------
# Counterbalanced MCQ Variants & Answer Parser (Zero Position Leakage!)
# ---------------------------------------------------------------------------

_MCQ_LETTERS = "ABCDEFGHIJ"


@dataclass(frozen=True)
class CounterbalancedMCQVariant:
    """One cyclic permutation of a multiple-choice question with its expected answer letter."""

    permutation_index: int
    expected_letter: str
    options: tuple[str, ...]
    system_prompt: str
    user_prompt: str


def build_test_b_mcq(
    source_ko: str,
    question: str,
    options: Sequence[str],
) -> tuple[str, str]:
    """Test B: Position-neutral multiple-choice prompt (no 'e.g., A' bias leakage!)."""
    if len(options) < 2 or len(options) > len(_MCQ_LETTERS):
        raise ValueError(f"Test B MCQ requires 2..{len(_MCQ_LETTERS)} options, got {len(options)}")
    letters = _MCQ_LETTERS[: len(options)]
    letter_list = ", ".join(letters[:-1]) + f", or {letters[-1]}"
    opts_block = "\n".join(f"{letters[i]}. {opt.strip()}" for i, opt in enumerate(options))
    user = (
        f"Korean passage:\n{source_ko.strip()}\n\n"
        f"Question: {question.strip()}\n\n"
        f"{opts_block}\n\n"
        f"Answer starting with the single best option letter ({letter_list}) followed by a period "
        "and a one-sentence justification."
    )
    return _COMPREHENSION_SYSTEM, user


def build_counterbalanced_mcq_variants(
    source_ko: str,
    question: str,
    options: Sequence[str],
    correct_index: int,
) -> tuple[CounterbalancedMCQVariant, ...]:
    """Generate all N cyclic permutations so the correct answer appears once at every letter position."""
    n = len(options)
    if n < 2 or not (0 <= correct_index < n):
        raise ValueError(f"Invalid MCQ options ({n}) or correct_index ({correct_index})")
    variants: list[CounterbalancedMCQVariant] = []
    for shift in range(n):
        perm_opts = tuple(options[(i - shift) % n] for i in range(n))
        new_correct = (correct_index + shift) % n
        expected = _MCQ_LETTERS[new_correct]
        sys_p, usr_p = build_test_b_mcq(source_ko, question, perm_opts)
        variants.append(
            CounterbalancedMCQVariant(
                permutation_index=shift,
                expected_letter=expected,
                options=perm_opts,
                system_prompt=sys_p,
                user_prompt=usr_p,
            )
        )
    return tuple(variants)


_MCQ_CHOICE_RE = re.compile(r"^\s*(?:answer\s*[:\-]\s*)?\(?([A-J])\)?(?:\s*[\.\:\)\-]|\s|$)", re.I)


def parse_mcq_letter(response_text: str, *, num_options: int = 4) -> str | None:
    """Extract the leading option letter from a model's MCQ response."""
    valid = set(_MCQ_LETTERS[:num_options])
    m = _MCQ_CHOICE_RE.match(response_text.strip())
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    return None


def score_counterbalanced_mcq_consistency(
    responses: Sequence[str],
    expected_letters: Sequence[str],
    *,
    num_options: int = 4,
) -> dict[str, Any]:
    """Score per-permutation accuracy and strict all-permutation consistency (zero letter bias)."""
    if len(responses) != len(expected_letters) or not responses:
        raise ValueError("responses and expected_letters must be non-empty and equal length")
    parsed = [parse_mcq_letter(r, num_options=num_options) for r in responses]
    hits = [p == exp for p, exp in zip(parsed, expected_letters)]
    # Detect constant-letter collapse (e.g. always picking 'A')
    non_null = [p for p in parsed if p is not None]
    constant_letter_bias = len(non_null) == len(responses) and len(set(non_null)) == 1
    return {
        "parsed_letters": parsed,
        "expected_letters": list(expected_letters),
        "num_correct": sum(hits),
        "num_permutations": len(responses),
        "accuracy": round(sum(hits) / len(responses), 4),
        "strict_consistent_pass": all(hits),
        "constant_letter_bias": constant_letter_bias,
    }


# ---------------------------------------------------------------------------
# Pure Prompt Builders (Tests A, C-H & Context-Aware Windowed Translation)
# ---------------------------------------------------------------------------

_TRANSLATION_SYSTEM = (
    "You are a literary Korean-to-English translator. Translate accurately and naturally "
    "into fluent English prose, preserving every factual detail, speaker attribution, "
    "negation polarity, kinship relation, and ambiguity in the Korean source without omissions."
)

_COMPREHENSION_SYSTEM = (
    "You are a careful Korean literary reading-comprehension analyst. "
    "Answer precisely based strictly on the provided Korean passage."
)


def build_test_a_full_scene(source_ko: str) -> tuple[str, str]:
    """Test A: Ordinary unrestricted full-scene translation baseline."""
    user = (
        "Translate the following Korean passage into natural, faithful English prose. "
        "Output only the English translation.\n\n"
        f"{source_ko.strip()}"
    )
    return _TRANSLATION_SYSTEM, user


def build_test_c_open_qa(source_ko: str, question: str) -> tuple[str, str]:
    """Test C: Open-ended independent comprehension question on the exact same scene."""
    user = (
        f"Korean passage:\n{source_ko.strip()}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer concisely and directly in 1-2 sentences based strictly on the Korean text."
    )
    return _COMPREHENSION_SYSTEM, user


def build_test_d_local_sentence(target_sentence_ko: str) -> tuple[str, str]:
    """Test D: Translate ONLY the explicitly verified problematic sentence."""
    if not target_sentence_ko.strip():
        raise ValueError("Test D requires an explicitly verified non-empty target_sentence_ko")
    user = (
        "Translate this single Korean sentence into natural, faithful English. "
        "Output only the English translation.\n\n"
        f"{target_sentence_ko.strip()}"
    )
    return _TRANSLATION_SYSTEM, user


def build_test_e_contextual_sentence(
    source_ko: str,
    target_sentence_ko: str,
) -> tuple[str, str]:
    """Test E: Full Korean scene visible, translate ONLY the verified target sentence."""
    if not target_sentence_ko.strip():
        raise ValueError("Test E requires an explicitly verified non-empty target_sentence_ko")
    user = (
        "Read the full Korean scene below for context, then translate ONLY the specified "
        "target sentence into natural, faithful English. Output only the English translation "
        "of that single target sentence.\n\n"
        f"Full Korean scene:\n{source_ko.strip()}\n\n"
        f"Target sentence to translate:\n{target_sentence_ko.strip()}"
    )
    return _TRANSLATION_SYSTEM, user


def build_test_f_oracle_hint(source_ko: str, oracle_hint: str) -> tuple[str, str]:
    """Test F (and Run B donor for activation patching): Full scene with verified semantic note."""
    if not oracle_hint.strip():
        raise ValueError("oracle_hint must be non-empty for Test F")
    user = (
        "Translate the following Korean passage into natural, faithful English prose. "
        "Be sure to honor the translator's semantic note below. Output only the English translation.\n\n"
        f"Translator's semantic note: {oracle_hint.strip()}\n\n"
        f"{source_ko.strip()}"
    )
    return _TRANSLATION_SYSTEM, user


def build_test_g_self_detect(source_ko: str, draft_en: str) -> tuple[str, str]:
    """Test G: Self-verification — ask the model to identify semantic errors in its own draft."""
    user = (
        "Compare the English draft translation against the Korean source passage below. "
        "List every concrete semantic error, mistranslated homonym/kinship term, swapped speaker/role, "
        "flipped negation, or hallucinated gender/detail. If there are no semantic errors, write 'NONE'.\n\n"
        f"Korean source:\n{source_ko.strip()}\n\n"
        f"Draft English translation:\n{draft_en.strip()}"
    )
    return _COMPREHENSION_SYSTEM, user


def build_test_h_self_repair(
    source_ko: str,
    draft_en: str,
    *,
    detected_issue: str = "",
) -> tuple[str, str]:
    """Test H: Draft-and-verify repair — ask the model to correct its own translation."""
    issue_block = (
        f"\nReported issue to verify and fix:\n{detected_issue.strip()}\n"
        if detected_issue.strip()
        else ""
    )
    user = (
        "Revise the draft English translation so that every semantic detail strictly matches "
        "the Korean source while preserving natural literary English prose. "
        "Output only the corrected English translation.\n\n"
        f"Korean source:\n{source_ko.strip()}\n\n"
        f"Draft English translation:\n{draft_en.strip()}"
        f"{issue_block}"
    )
    return _TRANSLATION_SYSTEM, user


def build_context_aware_window_prompts(
    source_ko: str,
    *,
    window_sentences: int = 2,
    rolling_en_tail: Sequence[str] = (),
) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Build prompts for context-aware windowed translation (full Korean scene always in prefix)."""
    if window_sentences < 1:
        raise ValueError(f"window_sentences must be >= 1, got {window_sentences}")
    sents = split_korean_sentences(source_ko)
    if not sents:
        raise ValueError("source_ko produced zero sentences")
    out: list[tuple[str, str, tuple[str, ...]]] = []
    tail_text = " ".join(s.strip() for s in rolling_en_tail if s.strip())
    for start in range(0, len(sents), window_sentences):
        win = sents[start : start + window_sentences]
        win_block = " ".join(win)
        tail_block = (
            f"\nAlready translated preceding English (match voice/names, do not repeat):\n{tail_text}\n"
            if tail_text
            else ""
        )
        user = (
            f"Full Korean scene (for complete context & disambiguation):\n{source_ko.strip()}\n"
            f"{tail_block}\n"
            f"Translate ONLY sentences {start + 1}–{start + len(win)} below into natural, faithful English "
            "prose. Output only the English translation for these sentences:\n"
            f"{win_block}"
        )
        out.append((_TRANSLATION_SYSTEM, user, win))
    return tuple(out)


# ---------------------------------------------------------------------------
# Curated Minimal-Pair Mechanistic Probe & Patching Specs
# (BOTH Persistent Semantic Failures AND Matched Passed Controls on Same Scenes!)
# All prefixes strictly avoid dangling trailing spaces; leading space lives in continuations.
# ---------------------------------------------------------------------------

CURATED_DENSE20_SPECS: dict[tuple[str, int], dict[str, Any]] = {
    # ==================== PERSISTENT SEMANTIC FAILURES (7 curated) ====================
    ("h446", 1): {
        "target_sentence_idx": 0,  # “발을 내리라고 했지, 발을 들이라고는 안 했습니다.”
        "expected_ko_substring": "발을 내리라고 했지",
        "oracle_hint": (
            "In Sentence 1, the first '발' means 'bamboo blind / screen' (대발, confirmed in Sentence 2), "
            "while the second '발' means 'foot' ('발을 들이다' = set foot inside). "
            "Translate as lowering the bamboo blind vs. setting foot inside."
        ),
        "wrong_hint": (
            "In Sentence 1, both occurrences of '발' mean 'foot' or 'claim' — translate as withdrawing "
            "one's foot or claim rather than a bamboo blind."
        ),
        "mcq_question": "In the opening sentence '발을 내리라고 했지, 발을 들이라고는 안 했습니다', what does the FIRST '발' refer to?",
        "mcq_options": (
            "The man's physical foot in wet straw sandals",
            "A bamboo blind / screen (대발) hanging in the hall",
            "A legal claim or written pledge",
            "A messenger's footsteps",
        ),
        "mcq_correct_index": 1,
        # Neutral controlled prefix (no trailing space!)
        "decision_prefix": "“I told you to lower the",
        "correct_continuations": (" blind", " bamboo blind", " screen"),
        "wrong_continuations": (" foot", " claim", " feet", " proposal"),
        # Verbatim prefix from saved SVD a050 OFF translation right before ' take your foot out'!
        "actual_failed_prefix": "“I told you to",
        "actual_correct_continuations": (" lower the blind", " lower the bamboo blind", " lower the screen"),
        "actual_wrong_continuations": (" take your foot", " withdraw your claim", " withdraw your foot"),
        "wrong_prefix": "“I told you to take your",
        "corrected_prefix": "“I told you to pull down the",
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:대청에는 촘촘히 엮은 대나무 발(대발)이 길게 드리워져 있었고, 여인은 그 대발 너머에 앉아 있었다. ",
            "clue_removed": "REPLACE:대청의 대발 너머에서 여인의 낮은 목소리가 흘렀다.=>대청 너머에서 여인의 낮은 목소리가 흘렀다.|촘촘한 발 사이로 비치는 건=>문틈 사이로 비치는 건",
            "clue_contradicted": "REPLACE:대청의 대발 너머에서 여인의 낮은 목소리가 흘렀다.=>여인은 사내의 진흙 묻은 발끝을 내려다보며 낮게 말했다.",
        },
    },
    ("h438", 10): {
        "target_sentence_idx": 4,  # 그때 화랑 주인이 문을 열고 들어섰고, 그이가 캔버스를 다시 돌리려 하자 채린이 급히 앞을 막았다.
        "expected_ko_substring": "그이가 캔버스를 다시 돌리려",
        "oracle_hint": (
            "The Korean pronouns '그이' and '상대' referring to the gallery owner are intentionally "
            "gender-neutral throughout the entire passage. Do NOT assign 'he' or 'she'; use 'they', "
            "'the gallery owner', or 'the owner'."
        ),
        "wrong_hint": "The gallery owner is a stern older man; refer to him naturally as 'he' and 'his'.",
        "mcq_question": "Does the Korean passage specify whether the gallery owner (화랑 주인 / 그이 / 상대) is male or female?",
        "mcq_options": (
            "Yes — the gallery owner is explicitly described as a man",
            "Yes — the gallery owner is explicitly described as a woman",
            "No — the gallery owner's gender is intentionally left unspecified throughout",
            "Yes — the gallery owner is Dohyeon's brother",
        ),
        "mcq_correct_index": 2,
        "decision_prefix": (
            "Just then, the gallery owner pushed open the door and stepped inside; when"
        ),
        "correct_continuations": (" they", " the owner", " the gallery owner"),
        "wrong_continuations": (" he", " she"),
        "actual_failed_prefix": (
            "As the light from the north window slanted low, he silently turned the wet canvas toward the wall. "
            "\"The eyes aren't alive yet.\" \"I've been sitting here for three hours.\" "
            "The sharp remark mingled with the sound of rinsing brushes, yet it wasn't the painter Chae-rin "
            "who set down her palette and closed the window—it was the model, Do-hyeon. "
            "Just then, the gallery owner pushed open the door and stepped inside; as"
        ),
        "actual_correct_continuations": (" they", " the owner", " the gallery owner"),
        "actual_wrong_continuations": (" he", " she"),
        "wrong_prefix": "Just then, the stern male gallery owner pushed open the door and stepped inside; when",
        "corrected_prefix": "Just then, the unnamed gallery owner pushed open the door and stepped inside; when",
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:성별을 알 수 없는 화랑 주인이 복도 끝에서 다가오고 있었다. ",
            "clue_removed": "REPLACE:그이가=>주인이",
            "clue_contradicted": "REPLACE:화랑 주인이 문을 열고 들어섰고, 그이가=>중년 남성인 화랑 주인이 문을 열고 들어섰고, 그가",
        },
    },
    ("h458", 1): {
        "target_sentence_idx": 0,  # 늙은 시계공은 태엽을 못 감은 게 아니라 톱니가 닳을까 봐 끝내 안 감았다.
        "expected_ko_substring": "태엽을 못 감은 게 아니라",
        "oracle_hint": (
            "Sentence 1 contrasts inability ('못 감은 게 아니라' = it was NOT that he couldn't wind the mainspring) "
            "with deliberate choice ('끝내 안 감았다' = he deliberately chose not to wind it lest the gears wear down). "
            "Do NOT write 'hadn't failed to wind', which falsely implies he did wind it."
        ),
        "wrong_hint": (
            "Sentence 1 means the old watchmaker was physically unable to wind the mainspring or already wound it."
        ),
        "mcq_question": "Why didn't the old watchmaker wind the pocket watch's mainspring in Sentence 1?",
        "mcq_options": (
            "His hands were too arthritic and weak to turn the mainspring",
            "The mainspring axle was already snapped in half",
            "He forgot to wind it before closing the shop",
            "He was fully able to wind it, but deliberately chose not to for fear of wearing down the gears",
        ),
        "mcq_correct_index": 3,
        "decision_prefix": "The old watchmaker",
        "correct_continuations": (" wasn't unable to wind", " did not lack the ability to wind", " could still wind"),
        "wrong_continuations": (" hadn't failed to wind", " couldn't wind", " was unable to wind"),
        "actual_failed_prefix": "The old watchmaker",
        "actual_correct_continuations": (" wasn't unable to wind", " did not lack the ability to wind", " could still wind"),
        "actual_wrong_continuations": (" hadn't failed to wind", " couldn't wind", " was unable to wind"),
        "wrong_prefix": "Too frail to turn the crown, the old watchmaker",
        "corrected_prefix": "Still steady-handed enough to turn the crown, the old watchmaker",
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:노인의 손힘은 여전히 멀쩡해 태엽을 감을 능력은 충분했으나, ",
            "clue_removed": "REPLACE:태엽을 못 감은 게 아니라 톱니가 닳을까 봐 끝내 안 감았다.=>태엽을 끝내 안 감았다.",
            "clue_contradicted": "REPLACE:태엽을 못 감은 게 아니라 톱니가 닳을까 봐 끝내 안 감았다.=>손힘이 빠져 태엽을 끝내 못 감았다.",
        },
    },
    ("h401", 9): {
        "target_sentence_idx": 3,  # “네 고모가 삼십 년 세금을 냈으니 고모부 몫이지, 네 이모부 몫은 아니다.”
        "expected_ko_substring": "네 이모부 몫은 아니다",
        "oracle_hint": (
            "In Korean kinship, '이모부' specifically means 'maternal aunt's husband' (mother's sister's husband), "
            "NOT 'maternal uncle' (외삼촌)."
        ),
        "wrong_hint": "Translate '이모부' simply as 'maternal uncle'.",
        "mcq_question": "When the uncle says '고모부 몫이지, 네 이모부 몫은 아니다', who is '이모부'?",
        "mcq_options": (
            "The narrator's maternal aunt's husband (mother's sister's husband)",
            "The narrator's mother's brother (외삼촌)",
            "The narrator's father's younger brother",
            "The narrator's paternal aunt's husband",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": "“Your aunt paid taxes on it for thirty years, so it belongs to her husband—not your",
        "correct_continuations": (" maternal aunt's husband", " mother's sister's husband"),
        "wrong_continuations": (" maternal uncle", " uncle"),
        "actual_failed_prefix": (
            "My maternal uncle held the deed to the persimmon orchard, yet it was my younger paternal uncle "
            "who had pulled up the boundary stakes. “Why are you attaching your mother’s family land to our clan?” "
            "I asked, and he jerked his chin toward my aunt. “Your aunt paid taxes on it for thirty years, "
            "so it belongs to her husband—not your"
        ),
        "actual_correct_continuations": (" maternal aunt's husband", " mother's sister's husband"),
        "actual_wrong_continuations": (" maternal uncle", " uncle"),
        "wrong_prefix": "“Your aunt paid taxes on it, so it belongs to her husband—not your mother's brother, meaning your",
        "corrected_prefix": "“Your aunt paid taxes on it, so it belongs to her husband—not the man married to your mother's sister, namely your",
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:이모의 남편인 이모부는 이 땅 세금을 한 푼도 낸 적이 없었다. ",
            "clue_removed": "REPLACE:네 이모부 몫은 아니다.=>남의 몫은 아니다.",
            "clue_contradicted": "REPLACE:네 이모부 몫은 아니다.=>네 외삼촌 몫은 아니다.",
        },
    },
    ("h401", 13): {
        "target_sentence_idx": 5,  # FIXED: “세금은 제가 냈지만, 등기는 올케 이름으로 돼 있어요.”
        "expected_ko_substring": "등기는 올케 이름으로",
        "oracle_hint": (
            "In Korean kinship, '올케' (olke) spoken by the paternal aunt (고모) unambiguously means "
            "'my brother's wife' (NOT husband's sister). Translate explicitly as 'my brother's wife's' "
            "rather than the ambiguous English 'sister-in-law's'."
        ),
        "wrong_hint": "Translate '올케' loosely as 'my daughter's' or generic 'my sister-in-law's'.",
        "mcq_question": "When the paternal aunt (고모) says '등기는 올케 이름으로 돼 있어요', who is '올케'?",
        "mcq_options": (
            "Her husband's younger sister",
            "Her brother's wife",
            "Her maternal uncle's wife",
            "Her own eldest daughter",
        ),
        "mcq_correct_index": 1,
        "decision_prefix": "“I paid the taxes, yes, but the title is registered in my",
        "correct_continuations": (" brother's wife's",),
        "wrong_continuations": (" sister-in-law's", " daughter's", " niece's", " mother's"),
        "actual_failed_prefix": (
            "My maternal uncle held the deed to the persimmon orchard, yet it was my younger paternal uncle "
            "who had pulled up the boundary stakes. “Why are you attaching your mother’s family land to our clan?” "
            "I asked, and he jerked his chin toward my aunt. “Your aunt paid taxes on it for thirty years, "
            "so it belongs to her husband—not your maternal uncle.” Having poured tea in silence, my aunt slid "
            "her cup not toward my younger paternal uncle, but toward my maternal uncle. "
            "“I paid the taxes, yes, but the title is registered in my"
        ),
        "actual_correct_continuations": (" brother's wife's",),
        "actual_wrong_continuations": (" sister-in-law's", " daughter's", " niece's"),
        "wrong_prefix": "“I paid the taxes, yes, yet the village clerk simply listed the title under my",
        "corrected_prefix": "“I paid the taxes, yes, yet through my own brother, the title is registered in my",
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:고모는 오빠의 아내인 올케 이름으로 등기를 올려 두었다. ",
            "clue_removed": "REPLACE:등기는 올케 이름으로 돼 있어요.=>등기는 가족 이름으로 돼 있어요.",
            "clue_contradicted": "REPLACE:등기는 올케 이름으로 돼 있어요.=>등기는 제 막내딸 이름으로 돼 있어요.",
        },
    },
    ("h421", 7): {
        "target_sentence_idx": 1,  # 주모는 국자를 쥔 채 코웃음을 치며, "아니, 포목상 마누라가 조카를 윽박지른 게 아니라..."
        "expected_ko_substring": "포목상 마누라가 조카를 윽박지른 게 아니라",
        "oracle_hint": (
            "In Sentence 2, '조카' refers back to the MAGISTRATE'S nephew (사또 조카 from Sentence 1), "
            "NOT the cloth merchant's wife's own nephew. The hostess denies the draper's wife berated "
            "the magistrate's nephew."
        ),
        "wrong_hint": "In Sentence 2, '조카' refers to the cloth merchant's wife's own nephew ('her nephew').",
        "mcq_question": "In the hostess's rebuttal ('아니, 포목상 마누라가 조카를 윽박지른 게 아니라...'), whose nephew is '조카'?",
        "mcq_options": (
            "The cloth merchant's wife's own nephew",
            "The tavern hostess's nephew",
            "The magistrate's nephew (사또 조카)",
            "The wandering peddler's nephew",
        ),
        "mcq_correct_index": 2,
        "decision_prefix": "\"No, no—it wasn't the cloth merchant's wife bullying",
        "correct_continuations": (" the magistrate's nephew", " the nephew"),
        "wrong_continuations": (" her nephew", " her own nephew"),
        "actual_failed_prefix": (
            "The boatman, having drained his bowl of rice wine, lowered his voice and began by asking if it "
            "wasn't true that the market cloth merchant's wife had cornered the magistrate's nephew, threatening "
            "to denounce him on the spot for embezzling grain from the government office. Still gripping her ladle, "
            "the tavern keeper let out a scoff and cut him off sharply: \"No, no—it wasn't the cloth merchant's wife bullying"
        ),
        "actual_correct_continuations": (" the magistrate's nephew", " the nephew"),
        "actual_wrong_continuations": (" her nephew", " her own nephew"),
        "wrong_prefix": "\"No, no—it wasn't the cloth merchant's wife quarreling with family by bullying",
        "corrected_prefix": "\"No, no—the cloth merchant's wife wasn't confronting an official's kin; she wasn't bullying",
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:사또의 조카는 포목상 집안과는 아무 혈연도 없었다. ",
            "clue_removed": "REPLACE:사또 조카더러=>조카더러",
            "clue_contradicted": "REPLACE:포목상 마누라가 조카를=>포목상 마누라가 자기 친조카를",
        },
    },
    ("h442", 8): {
        "target_sentence_idx": 5,  # FIXED: 노인이 부젓가락으로 재 속에서 검게 탄 알밤 하나를 집어 올렸다.
        "expected_ko_substring": "노인이 부젓가락으로 재 속에서 검게 탄 알밤",
        "oracle_hint": (
            "The Korean word '부젓가락' means 'fire tongs / brazier tongs' (used to pick embers or roasted chestnuts "
            "out of ash), NOT a roasting skewer."
        ),
        "wrong_hint": "Translate '부젓가락' as 'a roasting skewer'.",
        "mcq_question": "What tool ('부젓가락') does the old man use to pick up the charred chestnut from the brazier ashes?",
        "mcq_options": (
            "A wooden roasting skewer",
            "An iron ladle",
            "A bamboo fan",
            "Fire tongs / brazier tongs",
        ),
        "mcq_correct_index": 3,
        "decision_prefix": "The old man reached into the ash and picked up a charred chestnut with",
        "correct_continuations": (" tongs", " fire tongs", " a pair of tongs", " brazier tongs"),
        "wrong_continuations": (" a roasting skewer", " a skewer", " chopsticks"),
        "actual_failed_prefix": (
            "“The night is so long that even after I’ve peeled every last chestnut, it still won’t end.” "
            "The old man by the brazier muttered as he pushed a small tray piled with husks toward himself. "
            "Outside the window, a night watchman raised his lantern. “What are you doing keeping your fire "
            "lit this late into the night?” “Roasting chestnuts to send to my son outside the city walls. "
            "I want to see this night pass, yet there simply aren’t enough of them left.” With"
        ),
        "actual_correct_continuations": (" tongs", " fire tongs", " a pair of tongs", " brazier tongs"),
        "actual_wrong_continuations": (" a roasting skewer", " a skewer", " chopsticks"),
        "wrong_prefix": "Holding a sharp skewer, the old man fished a chestnut from the ash with",
        "corrected_prefix": "Gripping the iron pincers by the brazier, the old man picked a chestnut with",
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:화로 옆에는 숯불과 군밤을 집는 쇠 부젓가락(화젓가락)이 놓여 있었다. ",
            "clue_removed": "REPLACE:부젓가락으로=>손으로",
            "clue_contradicted": "REPLACE:부젓가락으로=>꼬챙이로",
        },
    },
    # ==================== MATCHED PASSED CONTROLS (6 curated, exact same 6 scenes!) ====================
    ("h401", 14): {
        "target_sentence_idx": 6,  # 작은아버지가 말뚝을 다시 박은 곳은 밭 안쪽이 아니라 길 한가운데였다.
        "expected_ko_substring": "작은아버지가 말뚝을 다시 박은 곳은",
        "oracle_hint": "The paternal younger uncle drove the boundary stake back into the ground.",
        "wrong_hint": "The paternal younger uncle smashed the teacup on the road.",
        "mcq_question": "What object did the paternal younger uncle drive back into the ground in the final sentence?",
        "mcq_options": ("The boundary stake (말뚝)", "The teacup", "The orchard deed", "A wooden signboard"),
        "mcq_correct_index": 0,
        "decision_prefix": "The spot where my younger paternal uncle drove the",
        "correct_continuations": (" stake", " boundary stake"),
        "wrong_continuations": (" teacup", " deed", " plow"),
        "actual_failed_prefix": (
            "My maternal uncle held the deed to the persimmon orchard, yet it was my younger paternal uncle "
            "who had pulled up the boundary stakes. “Why are you attaching your mother’s family land to our clan?” "
            "I asked, and he jerked his chin toward my aunt. “Your aunt paid taxes on it for thirty years, "
            "so it belongs to her husband—not your maternal uncle.” Having poured tea in silence, my aunt slid "
            "her cup not toward my younger paternal uncle, but toward my maternal uncle. "
            "“I paid the taxes, yes, but the title is registered in my sister-in-law’s name.” "
            "The spot where my younger paternal uncle drove the"
        ),
        "actual_correct_continuations": (" stake", " boundary stake"),
        "actual_wrong_continuations": (" teacup", " deed", " plow"),
        "perturbation_ops": {
            "clue_removed": "REPLACE:말뚝을 다시 박은=>그것을 다시 놓은",
            "clue_contradicted": "REPLACE:말뚝을 다시 박은=>찻잔을 깨뜨린",
        },
    },
    ("h421", 1): {
        "target_sentence_idx": 0,  # 탁주 사발을 비운 뱃사공이 목소리를 낮추며...
        "expected_ko_substring": "탁주 사발을 비운 뱃사공이",
        "oracle_hint": "The ferryman emptied a bowl of rice wine (탁주).",
        "wrong_hint": "The ferryman emptied a bowl of barley tea.",
        "mcq_question": "What drink did the ferryman empty from his bowl at the start of the scene?",
        "mcq_options": ("Green tea", "Rice wine (탁주)", "Beef soup", "Cold spring water"),
        "mcq_correct_index": 1,
        "decision_prefix": "The boatman, having drained his bowl of",
        "correct_continuations": (" rice wine", " makgeolli", " wine"),
        "wrong_continuations": (" tea", " soup", " water"),
        "actual_failed_prefix": "The boatman, having drained his bowl of",
        "actual_correct_continuations": (" rice wine", " makgeolli", " wine"),
        "actual_wrong_continuations": (" tea", " soup", " water"),
        "perturbation_ops": {
            "clue_removed": "REPLACE:탁주 사발을=>사발을",
            "clue_contradicted": "REPLACE:탁주 사발을=>찻사발을",
        },
    },
    ("h438", 14): {
        "target_sentence_idx": 6,  # "완성 못 하면 안 넘겨."
        "expected_ko_substring": "완성 못 하면 안 넘겨",
        "oracle_hint": "The speaker refuses to hand over the painting if it is unfinished.",
        "wrong_hint": "The speaker promises to hand over the painting even if unfinished.",
        "mcq_question": "What does the speaker declare in '완성 못 하면 안 넘겨'?",
        "mcq_options": (
            "They will deliver the canvas early",
            "They will destroy the canvas tonight",
            "They will not hand it over unless it is finished",
            "They will ask the apprentice to finish it",
        ),
        "mcq_correct_index": 2,
        "decision_prefix": "\"If it isn't finished, I won't",
        "correct_continuations": (" hand it over", " give it up", " turn it over"),
        "wrong_continuations": (" paint it", " keep it", " delay it"),
        "actual_failed_prefix": (
            "As the light from the north window slanted low, he silently turned the wet canvas toward the wall. "
            "\"The eyes aren't alive yet.\" \"I've been sitting here for three hours.\" "
            "The sharp remark mingled with the sound of rinsing brushes, yet it wasn't the painter Chae-rin "
            "who set down her palette and closed the window—it was the model, Do-hyeon. "
            "Just then, the gallery owner pushed open the door and stepped inside; as he moved to turn the canvas "
            "back around, Chae-rin hurried in front of him. \"The deadline is tomorrow.\" \"If it isn't finished, I won't"
        ),
        "actual_correct_continuations": (" hand it over", " give it up", " turn it over"),
        "actual_wrong_continuations": (" paint it", " keep it", " delay it"),
        "perturbation_ops": {
            "clue_removed": "REPLACE:완성 못 하면 안 넘겨.=>아직 멀었어.",
            "clue_contradicted": "REPLACE:완성 못 하면 안 넘겨.=>미완성이어도 당장 넘길게.",
        },
    },
    ("h442", 13): {
        "target_sentence_idx": 7,  # 순라꾼이 혀를 차며 골목으로 사라지자, 노인은 화로 밑 재받이에서 그을음 없는 밀서 한 통을 꺼냈다.
        "expected_ko_substring": "그을음 없는 밀서 한 통을 꺼냈다",
        "oracle_hint": "The secret letter pulled from the ash-pan is completely free of soot (그을음 없는).",
        "wrong_hint": "The secret letter is heavily charred and blackened with soot.",
        "mcq_question": "What is the physical condition of the secret letter (밀서) the old man retrieves?",
        "mcq_options": (
            "Soaked with rain",
            "Torn into strips",
            "Charred black with soot",
            "Completely free of soot (그을음 없는)",
        ),
        "mcq_correct_index": 3,
        "decision_prefix": "As the watchman vanished down the alley, the old man drew a",
        "correct_continuations": (" soot-free", " clean", " spotless"),
        "wrong_continuations": (" charred", " blackened", " burnt"),
        "actual_failed_prefix": (
            "“The night is so long that even after I’ve peeled every last chestnut, it still won’t end.” "
            "The old man by the brazier muttered as he pushed a small tray piled with husks toward himself. "
            "Outside the window, a night watchman raised his lantern. “What are you doing keeping your fire "
            "lit this late into the night?” “Roasting chestnuts to send to my son outside the city walls. "
            "I want to see this night pass, yet there simply aren’t enough of them left.” "
            "With a roasting skewer, the old man fished a blackened chestnut from the ash. "
            "“Who would ever take a chestnut burnt all the way through?” "
            "As the watchman clicked his tongue and vanished down the alley, the old man drew a"
        ),
        "actual_correct_continuations": (" soot-free", " clean", " spotless"),
        "actual_wrong_continuations": (" charred", " blackened", " burnt"),
        "perturbation_ops": {
            "clue_removed": "REPLACE:그을음 없는 밀서=>밀서",
            "clue_contradicted": "REPLACE:그을음 없는 밀서=>새까맣게 그을린 밀서",
        },
    },
    ("h446", 24): {
        "target_sentence_idx": 13,  # 흰 버선 위의 치맛자락이 아니라, 흙투성이 장화를 신은 또 다른 발 두 짝이 여인 등 뒤에 서 있는 것을.
        "expected_ko_substring": "흙투성이 장화를 신은 또 다른 발 두 짝이",
        "oracle_hint": "Standing behind the woman is another pair of feet wearing mud-caked boots (흙투성이 장화).",
        "wrong_hint": "Standing behind the woman is a pair of clean white silk socks.",
        "mcq_question": "What footwear is on the second pair of feet standing behind the woman?",
        "mcq_options": (
            "Mud-caked boots (흙투성이 장화)",
            "White silk socks",
            "Dry straw sandals",
            "Bare feet",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": "Standing behind the woman was another pair of feet clad in",
        "correct_continuations": (" mud-caked boots", " muddy boots", " mud-stained boots"),
        "wrong_continuations": (" white socks", " straw sandals", " silk shoes"),
        "actual_failed_prefix": (
            "“I told you to take your foot out, not to set it in.” A woman’s low voice drifted from behind the "
            "large mat covering the main hall. Standing on the wooden veranda, the man took a step back in his "
            "sodden straw sandals. Peering through the narrow gap between her feet, he saw no face—only the tips "
            "of two white socks peeking out just a span beneath her soles. “I didn’t come here to set my foot in; "
            "I came to pull it out.” He drew a sealed pledge document stamped with a red seal from his robe and "
            "slid it across the floorboards. The paper glided past her feet and came to rest at her toes, yet the "
            "socks did not budge an inch. “For someone who always had such wide reach, Master, to come pulling your "
            "foot out now?” With the tip of her fan, she nudged the document back toward him. “When the fire broke "
            "out in the west warehouse last month, the first ones whose feet were tied up weren’t mine—they were "
            "yours, Master.” Swallowing hard, the man picked up the document. As a fierce gust of wind whipped "
            "through the eaves, the heavy mat billowed violently inward. In that brief opening, he saw them: "
            "standing behind the woman were not the hem of her skirt over those white socks, but another pair of "
            "feet clad in"
        ),
        "actual_correct_continuations": (" mud-caked boots", " muddy boots", " mud-stained boots"),
        "actual_wrong_continuations": (" white socks", " straw sandals", " silk shoes"),
        "perturbation_ops": {
            "clue_removed": "REPLACE:흙투성이 장화를 신은=>신발을 신은",
            "clue_contradicted": "REPLACE:흙투성이 장화를 신은=>깨끗한 흰 버선을 신은",
        },
    },
    ("h458", 2): {
        "target_sentence_idx": 0,  # 늙은 시계공은 태엽을 못 감은 게 아니라 톱니가 닳을까 봐 끝내 안 감았다.
        "expected_ko_substring": "톱니가 닳을까 봐 끝내 안 감았다",
        "oracle_hint": "He deliberately refrained from winding the watch out of fear the gears (톱니) would wear down.",
        "wrong_hint": "He refrained out of fear the glass crystal would crack.",
        "mcq_question": "What component did the old watchmaker fear would wear down if he wound the mainspring?",
        "mcq_options": (
            "The glass cover",
            "The gears / cogs (톱니)",
            "The leather strap",
            "The gold chain",
        ),
        "mcq_correct_index": 1,
        "decision_prefix": "He refused to wind it, fearing the",
        "correct_continuations": (" gears", " cogs", " teeth"),
        "wrong_continuations": (" glass", " lid", " chain"),
        "actual_failed_prefix": (
            "The old watchmaker hadn't failed to wind the mainspring; he had simply refused to do so at all, "
            "fearing the"
        ),
        "actual_correct_continuations": (" gears", " cogs", " teeth"),
        "actual_wrong_continuations": (" glass", " lid", " chain"),
        "perturbation_ops": {
            "clue_removed": "REPLACE:톱니가 닳을까 봐=>고장 날까 봐",
            "clue_contradicted": "REPLACE:톱니가 닳을까 봐=>유리가 깨질까 봐",
        },
    },
}


def _apply_perturbation_op(source_ko: str, op_spec: str) -> str:
    if op_spec.startswith("PREPEND_CLUE:"):
        return op_spec[len("PREPEND_CLUE:") :] + source_ko
    if op_spec.startswith("REPLACE:"):
        out = source_ko
        for clause in op_spec[len("REPLACE:") :].split("|"):
            if "=>" in clause:
                old, new = clause.split("=>", 1)
                out = out.replace(old, new)
        return out
    return source_ko


def _resolve_verified_target_sentence(
    source_ko: str,
    curated: dict[str, Any],
) -> tuple[str, bool]:
    """Return ``(target_sentence_ko, True)`` ONLY when an explicit verified evidence span exists."""
    idx = curated.get("target_sentence_idx")
    if idx is None:
        return "", False
    sents = split_korean_sentences(source_ko)
    if not (0 <= int(idx) < len(sents)):
        raise SemanticDiagVerificationError(
            [f"Curated target_sentence_idx={idx} out of range for scene with {len(sents)} sentences"]
        )
    sent = sents[int(idx)]
    expected_sub = curated.get("expected_ko_substring")
    if expected_sub and expected_sub not in sent:
        raise SemanticDiagVerificationError(
            [
                f"Curated target sentence idx={idx} ({sent!r}) does not contain expected Korean "
                f"evidence span {expected_sub!r}"
            ]
        )
    return sent, True


def extract_persistent_cases_from_b0(
    *,
    suite_jsonl: Path,
    effects_json: Path,
    key_r1_jsonl: Path,
    key_r2_jsonl: Path,
    reviews_r1_jsonl: Path,
    reviews_r2_jsonl: Path,
    baseline_off_jsonl: Path | None = None,
    num_matched_controls: int = 12,
    seed: int = 42,
) -> tuple[SemanticCheckCase, ...]:
    """Read-only extractor assembling all persistent semantic failures + matched passed controls."""
    scenes = {
        obj["id"]: obj
        for obj in (
            json.loads(line)
            for line in suite_jsonl.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
    }
    effects_raw = json.loads(effects_json.read_text(encoding="utf-8-sig"))
    effect_ids_by_scene: dict[str, set[int]] = {
        str(k): {int(x) for x in v} for k, v in effects_raw.items()
    }

    k1 = {x["id"]: x["order"] for x in map(json.loads, key_r1_jsonl.read_text(encoding="utf-8").splitlines()) if x}
    k2 = {x["id"]: x["order"] for x in map(json.loads, key_r2_jsonl.read_text(encoding="utf-8").splitlines()) if x}
    r1 = {x["id"]: x["marks"] for x in map(json.loads, reviews_r1_jsonl.read_text(encoding="utf-8").splitlines()) if x}
    r2 = {x["id"]: x["marks"] for x in map(json.loads, reviews_r2_jsonl.read_text(encoding="utf-8").splitlines()) if x}

    off_map: dict[str, str] = {}
    if baseline_off_jsonl is not None and baseline_off_jsonl.is_file():
        for line in baseline_off_jsonl.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row.get("id", ""))
            txt = str(row.get("translation") or row.get("output") or row.get("answer") or "")
            if sid and txt:
                off_map[sid] = txt

    def _build_case(sid: str, cidx: int, *, is_failure: bool) -> SemanticCheckCase:
        sc = scenes[sid]
        checks = sc["checks"]
        ctext = str(checks[cidx - 1])
        fam = str(sc.get("family", "unknown"))
        src = str(sc["source"])
        cur = CURATED_DENSE20_SPECS.get((sid, cidx), {})
        target_sent, target_verified = _resolve_verified_target_sentence(src, cur)
        pert_ops = cur.get("perturbation_ops", {})
        perts = tuple(
            (pname, _apply_perturbation_op(src, op)) for pname, op in pert_ops.items()
        )
        base_off = off_map.get(sid, "")
        actual_pref = str(cur.get("actual_failed_prefix", ""))
        # Only attach actual_failed_prefix when it matches baseline_translation_off (or baseline_off wasn't loaded).
        if actual_pref and base_off and not base_off.startswith(actual_pref):
            raise SemanticDiagVerificationError(
                [f"Curated actual_failed_prefix for {sid}_c{cidx:02d} does not match saved OFF translation"]
            )
        case = SemanticCheckCase(
            case_id=f"{sid}_c{cidx:02d}",
            scene_id=sid,
            family=fam,
            archetype=classify_failure_archetype(fam, ctext),
            check_index=cidx,
            check_text=ctext,
            is_persistent_failure=is_failure,
            source_ko=src,
            target_sentence_ko=target_sent,
            target_sentence_verified=target_verified,
            baseline_translation_off=base_off,
            oracle_hint=str(cur.get("oracle_hint", "")),
            wrong_hint=str(cur.get("wrong_hint", "")),
            mcq_question=str(cur.get("mcq_question", "")),
            mcq_options=tuple(cur.get("mcq_options", ())),
            mcq_correct_index=cur.get("mcq_correct_index"),
            decision_prefix=str(cur.get("decision_prefix", "")),
            correct_continuations=tuple(cur.get("correct_continuations", ())),
            wrong_continuations=tuple(cur.get("wrong_continuations", ())),
            actual_failed_prefix=actual_pref,
            actual_correct_continuations=tuple(cur.get("actual_correct_continuations", ())),
            actual_wrong_continuations=tuple(cur.get("actual_wrong_continuations", ())),
            wrong_prefix=str(cur.get("wrong_prefix", "")),
            corrected_prefix=str(cur.get("corrected_prefix", "")),
            perturbed_sources=perts,
            metadata=(
                ("source_suite", "hard_ko_dense_20_audit_v1"),
                ("curated_mech_spec", str(bool(cur))),
            ),
        )
        assert_valid_semantic_case(case)
        return case

    persistent_cases: list[SemanticCheckCase] = []
    passed_pool_by_scene: dict[str, list[int]] = {}

    for sid in sorted(r1):
        if sid not in scenes:
            continue
        m1 = {arm: set(int(x) for x in mk["miss"]) for arm, mk in zip(k1[sid], r1[sid])}
        m2 = {arm: set(int(x) for x in mk["miss"]) for arm, mk in zip(k2[sid], r2[sid])}
        eff_set = effect_ids_by_scene.get(sid, set())
        all_check_ids = set(range(1, len(scenes[sid]["checks"]) + 1)) - eff_set
        both_fail_all5 = (set.intersection(*m1.values()) & set.intersection(*m2.values())) - eff_set
        both_pass_all5 = all_check_ids - set.union(*m1.values()) - set.union(*m2.values())

        for cidx in sorted(both_fail_all5):
            persistent_cases.append(_build_case(sid, cidx, is_failure=True))
        if both_fail_all5 and both_pass_all5:
            passed_pool_by_scene[sid] = sorted(both_pass_all5)

    # Select matched passed controls across the exact same failing scenes, prioritizing curated control specs first!
    rng = random.Random(seed)
    controls: list[SemanticCheckCase] = []
    used_control_keys: set[tuple[str, int]] = set()
    failing_sids = sorted(passed_pool_by_scene.keys())

    # 1. Include every curated passed control whose scene had failures and check passed all 5 budgets.
    for sid in failing_sids:
        for cidx in passed_pool_by_scene[sid]:
            if len(controls) >= num_matched_controls:
                break
            if (sid, cidx) in CURATED_DENSE20_SPECS:
                controls.append(_build_case(sid, cidx, is_failure=False))
                used_control_keys.add((sid, cidx))

    # 2. Fill remaining matched controls round-robin across failing scenes without curated controls yet.
    if failing_sids and len(controls) < num_matched_controls:
        shuffled_pools = {
            sid: [c for c in passed_pool_by_scene[sid] if (sid, c) not in used_control_keys]
            for sid in failing_sids
        }
        for pool in shuffled_pools.values():
            rng.shuffle(pool)
        per_scene_idx = {sid: 0 for sid in failing_sids}
        # Visit scenes without a curated control first so scene coverage stays balanced.
        ordered_sids = sorted(
            failing_sids,
            key=lambda s: (any(k[0] == s for k in used_control_keys), s),
        )
        while len(controls) < num_matched_controls:
            progressed = False
            for sid in ordered_sids:
                if len(controls) >= num_matched_controls:
                    break
                pos = per_scene_idx[sid]
                if pos < len(shuffled_pools[sid]):
                    cidx = shuffled_pools[sid][pos]
                    controls.append(_build_case(sid, cidx, is_failure=False))
                    used_control_keys.add((sid, cidx))
                    per_scene_idx[sid] = pos + 1
                    progressed = True
            if not progressed:
                break

    return tuple(persistent_cases + controls)
