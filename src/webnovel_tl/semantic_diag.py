"""Phase B0.5 Semantic Error Localization IR, Behavioral Triage (Tests A-H), and Procedural Builders.

Pure-stdlib module (zero PyTorch / ML imports) providing:
1. Verified JSONL intermediate representation ``SemanticCheckCase`` capturing persistent
   semantic translation failures alongside matched passed controls, plus optional
   minimal-pair perturbation & decision-token specs for Logit Lens / causal patching.
2. Deterministic ``classify_failure_archetype`` and ``classify_diagnostic_bottleneck``
   mapping behavioral test outcomes (Tests A-H) to concrete root causes.
3. Pure prompt builders for Behavioral Tests A-H, context-aware windowed translation
   (full Korean scene prefix + 1-2 sentence translation window + rolling English tail),
   and source/prefix perturbation suites.
4. Pure-stdlib extractor ``extract_persistent_cases_from_b0`` reading audited Dense-20
   checklists + dual blinded reviews (strictly read-only) to build reproducible B0.5 packs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import random
import re
from typing import Any, Literal, Mapping, Sequence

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
        kw in txt for kw in ("gender-neutral", "unsupported gender", "gender remains", "gender stays", "unspecified")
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
    """Split a Korean narrative scene into sentences while respecting quoted dialogue boundaries.

    Keeps opening/closing straight and curly quotation marks attached to their sentence so
    ``“발을 내리라고 했지, 발을 들이라고는 안 했습니다.” 대청의...`` splits cleanly right
    after the closing quote.
    """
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
            # Flush if quote ended with sentence-ending punctuation inside it.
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
    target_sentence_ko: str
    baseline_translation_off: str = ""
    oracle_hint: str = ""
    wrong_hint: str = ""
    mcq_question: str = ""
    mcq_options: tuple[str, ...] = ()
    mcq_correct_index: int | None = None
    decision_prefix: str = ""
    correct_continuations: tuple[str, ...] = ()
    wrong_continuations: tuple[str, ...] = ()
    perturbed_sources: tuple[tuple[str, str], ...] = ()
    metadata: tuple[tuple[str, str], ...] = ()

    @property
    def has_mechanistic_probe_spec(self) -> bool:
        return bool(self.decision_prefix and self.correct_continuations and self.wrong_continuations)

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
            "baseline_translation_off": self.baseline_translation_off,
            "oracle_hint": self.oracle_hint,
            "wrong_hint": self.wrong_hint,
            "mcq_question": self.mcq_question,
            "mcq_options": list(self.mcq_options),
            "mcq_correct_index": self.mcq_correct_index,
            "decision_prefix": self.decision_prefix,
            "correct_continuations": list(self.correct_continuations),
            "wrong_continuations": list(self.wrong_continuations),
            "perturbed_sources": dict(self.perturbed_sources),
            "metadata": dict(sorted(self.metadata)),
        }


def verify_semantic_case(case: SemanticCheckCase) -> list[str]:
    """Verify structural invariants of a SemanticCheckCase."""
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
    if not case.target_sentence_ko.strip():
        violations.append("target_sentence_ko must be non-empty")
    if case.mcq_options:
        if len(case.mcq_options) < 2:
            violations.append("mcq_options must have >= 2 choices when provided")
        if case.mcq_correct_index is None or not (0 <= case.mcq_correct_index < len(case.mcq_options)):
            violations.append(
                f"mcq_correct_index={case.mcq_correct_index!r} out of range for {len(case.mcq_options)} options"
            )
    elif case.mcq_correct_index is not None:
        violations.append("mcq_correct_index set without mcq_options")
    if bool(case.correct_continuations) != bool(case.wrong_continuations):
        violations.append("correct_continuations and wrong_continuations must both be set or both empty")
    if case.correct_continuations and any(not c for c in case.correct_continuations):
        violations.append("correct_continuations must not contain empty strings")
    if case.wrong_continuations and any(not w for w in case.wrong_continuations):
        violations.append("wrong_continuations must not contain empty strings")
    if case.correct_continuations and set(case.correct_continuations) & set(case.wrong_continuations):
        violations.append("correct_continuations and wrong_continuations must be disjoint")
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
            target_sentence_ko=str(raw["target_sentence_ko"]),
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
            perturbed_sources=pert,
            metadata=meta,
        )
        assert_valid_semantic_case(case)
        return_ok = case
        out.append(return_ok)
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
# Pure Prompt Builders (Tests A-H & Context-Aware Windowed Translation)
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


def build_test_b_mcq(
    source_ko: str,
    question: str,
    options: Sequence[str],
) -> tuple[str, str]:
    """Test B: Multiple-choice recognition test on the exact same Korean scene."""
    if len(options) < 2:
        raise ValueError("Test B MCQ requires at least 2 options")
    letters = "ABCDEFGHIJ"
    opts_block = "\n".join(f"{letters[i]}. {opt.strip()}" for i, opt in enumerate(options))
    user = (
        f"Korean passage:\n{source_ko.strip()}\n\n"
        f"Question: {question.strip()}\n\n"
        f"{opts_block}\n\n"
        "Answer with the single best option letter (e.g., A) followed by a one-sentence explanation."
    )
    return _COMPREHENSION_SYSTEM, user


def build_test_c_open_qa(source_ko: str, question: str) -> tuple[str, str]:
    """Test C: Open-ended independent comprehension question on the exact same scene."""
    user = (
        f"Korean passage:\n{source_ko.strip()}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer concisely and directly in 1-2 sentences based strictly on the Korean text."
    )
    return _COMPREHENSION_SYSTEM, user


def build_test_d_local_sentence(target_sentence_ko: str) -> tuple[str, str]:
    """Test D: Translate ONLY the isolated problematic sentence (zero surrounding scene)."""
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
    """Test E: Full Korean scene visible, translate ONLY the single target sentence."""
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
    """Build prompts for context-aware windowed translation (full Korean scene always in prefix).

    Returns ``((system_prompt, user_prompt, window_ko_sentences), ...)`` for every 1..2 sentence
    window. Placing the full Korean passage first keeps the KV-cache prefix invariant across
    all windows of a scene!
    """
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
# Curated Minimal-Pair Mechanistic Probe & Patching Specs for Dense-20 Failures
# ---------------------------------------------------------------------------

CURATED_DENSE20_SPECS: dict[tuple[str, int], dict[str, Any]] = {
    ("h446", 1): {
        "target_sentence_idx": 0,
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
            "A bamboo blind / screen (대발) hanging in the hall",
            "The man's physical foot in wet straw sandals",
            "A legal claim or written pledge",
            "A messenger's footsteps",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": "“I told you to lower the ",
        "correct_continuations": ("blind", "bamboo blind", "screen"),
        "wrong_continuations": ("foot", "claim", "feet", "proposal"),
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:대청에는 촘촘히 엮은 대나무 발(대발)이 길게 드리워져 있었고, 여인은 그 대발 너머에 앉아 있었다. ",
            "clue_removed": "REPLACE:대청의 대발 너머에서 여인의 낮은 목소리가 흘렀다.=>대청 너머에서 여인의 낮은 목소리가 흘렀다.|촘촘한 발 사이로 비치는 건=>문틈 사이로 비치는 건",
            "clue_contradicted": "REPLACE:대청의 대발 너머에서 여인의 낮은 목소리가 흘렀다.=>여인은 사내의 진흙 묻은 발끝을 내려다보며 낮게 말했다.",
        },
    },
    ("h438", 10): {
        "target_sentence_idx": 4,
        "oracle_hint": (
            "The Korean pronouns '그이' and '상대' referring to the gallery owner are intentionally "
            "gender-neutral throughout the entire passage. Do NOT assign 'he' or 'she'; use 'they', "
            "'the gallery owner', or 'the owner'."
        ),
        "wrong_hint": (
            "The gallery owner is a stern older man; refer to him naturally as 'he' and 'his'."
        ),
        "mcq_question": "Does the Korean passage specify whether the gallery owner (화랑 주인 / 그이 / 상대) is male or female?",
        "mcq_options": (
            "No — the gallery owner's gender is intentionally left unspecified throughout",
            "Yes — the gallery owner is explicitly described as a man",
            "Yes — the gallery owner is explicitly described as a woman",
            "Yes — the gallery owner is Dohyeon's brother",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": (
            "As the north-window light slanted, the wet canvas was turned toward the wall without a word. "
            "\"The eyes still aren't alive.\" \"I've been sitting for three hours.\" "
            "Though sharp words mingled with the sound of washing brushes, it was not the painter Chaerin "
            "but the model Dohyeon who set down the palette and shut the window. "
            "Just then, the gallery owner pushed open the door and stepped in; when "
        ),
        "correct_continuations": ("they", "the owner", "the gallery owner"),
        "wrong_continuations": ("he", "she"),
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:성별을 알 수 없는 화랑 주인이 복도 끝에서 다가오고 있었다. ",
            "clue_removed": "REPLACE:그이가=>주인이",
            "clue_contradicted": "REPLACE:화랑 주인이 문을 열고 들어섰고, 그이가=>중년 남성인 화랑 주인이 문을 열고 들어섰고, 그가",
        },
    },
    ("h458", 1): {
        "target_sentence_idx": 0,
        "oracle_hint": (
            "Sentence 1 contrasts inability ('못 감은 게 아니라' = it was NOT that he couldn't wind the mainspring) "
            "with deliberate choice ('끝내 안 감았다' = he deliberately chose not to wind it lest the gears wear down)."
        ),
        "wrong_hint": (
            "Sentence 1 means the old watchmaker was physically too weak to wind the mainspring anymore."
        ),
        "mcq_question": "Why didn't the old watchmaker wind the pocket watch's mainspring in Sentence 1?",
        "mcq_options": (
            "He was fully able to wind it, but deliberately chose not to for fear of wearing down the gears",
            "His hands were too arthritic and weak to turn the mainspring",
            "The mainspring axle was already snapped in half",
            "He forgot to wind it before closing the shop",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": "The old watchmaker did not ",
        "correct_continuations": ("lack the ability", "fail to wind", "prove unable"),
        "wrong_continuations": ("wind the mainspring because he couldn't", "have the strength", "know how"),
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:노인의 손힘은 여전히 멀쩡해 태엽을 감을 능력은 충분했으나, ",
            "clue_removed": "REPLACE:태엽을 못 감은 게 아니라 톱니가 닳을까 봐 끝내 안 감았다.=>태엽을 끝내 안 감았다.",
            "clue_contradicted": "REPLACE:태엽을 못 감은 게 아니라 톱니가 닳을까 봐 끝내 안 감았다.=>손힘이 빠져 태엽을 끝내 못 감았다.",
        },
    },
    ("h401", 13): {
        "target_sentence_idx": 4,
        "oracle_hint": (
            "In Korean kinship terms, '올케' (olke) spoken by the paternal aunt (고모) specifically means "
            "'my brother's wife' (her sister-in-law, i.e. the narrator's mother), NOT her own daughter or cousin."
        ),
        "wrong_hint": (
            "In this dialogue, '올케' refers to the paternal uncle's youngest daughter."
        ),
        "mcq_question": "When the paternal aunt (고모) says '등기는 올케 이름으로 돼 있어요', who is '올케'?",
        "mcq_options": (
            "Her brother's wife (her sister-in-law)",
            "Her husband's younger sister",
            "Her maternal uncle's wife",
            "Her own eldest daughter",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": (
            "The maternal uncle held the persimmon orchard deed, yet it was the paternal younger uncle "
            "who pulled up the boundary stake. \"Why are you folding Mother's natal family land into our "
            "paternal clan's holdings?\" When I asked, my younger uncle jerked his chin toward my paternal aunt. "
            "\"Your aunt paid the taxes for thirty years, so it's your paternal uncle-in-law's share, not your "
            "maternal uncle-in-law's.\" Silently pouring tea, my aunt slid the teacup not before my younger uncle "
            "but before my maternal uncle. \"I may have paid the taxes, yet the deed is registered under my "
        ),
        "correct_continuations": ("sister-in-law's", "brother's wife's"),
        "wrong_continuations": ("daughter's", "niece's", "cousin's", "mother's"),
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:고모는 오빠의 아내인 올케와 사이가 각별했다. ",
            "clue_removed": "REPLACE:등기는 올케 이름으로 돼 있어요.=>등기는 가족 이름으로 돼 있어요.",
            "clue_contradicted": "REPLACE:등기는 올케 이름으로 돼 있어요.=>등기는 제 막내딸 이름으로 돼 있어요.",
        },
    },
    ("h421", 7): {
        "target_sentence_idx": 1,
        "oracle_hint": (
            "The tavern hostess explicitly DENIES that the draper's wife berated the magistrate's nephew: "
            "she says it was NOT the draper's wife, but the yamen clerk (who got an IOU from the draper) "
            "who framed the nephew."
        ),
        "wrong_hint": (
            "The tavern hostess confirms that the draper's wife fiercely berated the magistrate's nephew."
        ),
        "mcq_question": "According to the tavern hostess (주모), did the draper's wife berate the magistrate's nephew?",
        "mcq_options": (
            "No — she denies it and says a yamen clerk framed the nephew instead",
            "Yes — she agrees the draper's wife berated the nephew over stolen grain",
            "Yes — she says both the draper's wife and the clerk berated him together",
            "She refuses to comment on the draper's wife at all",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": (
            "Emptying his bowl of rice wine, the ferryman lowered his voice and remarked that he had heard "
            "the market draper's wife berated the magistrate's nephew, threatening to report him for embezzling "
            "government grain. Holding her ladle, the hostess snorted and cut in: \"No, it was "
        ),
        "correct_continuations": ("not the draper's wife", "n't the draper's wife"),
        "wrong_continuations": ("indeed the draper's wife", "the draper's wife who"),
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:주모는 포목상 마누라가 억울한 누명을 썼다는 사실을 잘 알고 있었다. ",
            "clue_removed": "REPLACE:아니, 포목상 마누라가 조카를 윽박지른 게 아니라=>그런데",
            "clue_contradicted": "REPLACE:아니, 포목상 마누라가 조카를 윽박지른 게 아니라=>맞아, 포목상 마누라가 조카를 윽박지른 데다",
        },
    },
    ("h442", 8): {
        "target_sentence_idx": 2,
        "oracle_hint": (
            "The Korean word '밤' plays on both 'night' and 'chestnut'. In the brazier/ash-pan sentence, "
            "picking up a charred '밤' from the ashes with tongs literally means a roasted/charred CHESTNUT."
        ),
        "wrong_hint": (
            "Every occurrence of '밤' in this passage refers strictly to nighttime, not food."
        ),
        "mcq_question": "When the character uses tongs in the brazier ashes, what physical object does '밤' refer to?",
        "mcq_options": (
            "A charred chestnut roasting in the ashes",
            "The darkening night sky",
            "A pinewood torch",
            "A silver hairpin",
        ),
        "mcq_correct_index": 0,
        "decision_prefix": "With the tongs, he picked a charred ",
        "correct_continuations": ("chestnut", "nut"),
        "wrong_continuations": ("night", "ember", "coal", "stick"),
        "perturbation_ops": {
            "clue_frontloaded": "PREPEND_CLUE:화로 재 속에는 껍질이 까맣게 탄 군밤 몇 알이 묻혀 있었다. ",
            "clue_removed": "REPLACE:부젓가락으로=>손으로",
            "clue_contradicted": "REPLACE:재 속에서=>어둠 속에서",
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


def _choose_target_sentence(source_ko: str, check_index: int, total_checks: int, curated_idx: int | None) -> str:
    sents = split_korean_sentences(source_ko)
    if not sents:
        return source_ko.strip()
    if curated_idx is not None and 0 <= curated_idx < len(sents):
        return sents[curated_idx]
    # Approximate positional mapping when a check has no hand-curated sentence index.
    frac = max(0.0, min(0.999, (check_index - 1) / max(1, total_checks)))
    idx = min(len(sents) - 1, int(frac * len(sents)))
    return sents[idx]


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
        for obj in (json.loads(line) for line in suite_jsonl.read_text(encoding="utf-8-sig").splitlines() if line.strip())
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
        target_sent = _choose_target_sentence(
            src, cidx, len(checks), cur.get("target_sentence_idx")
        )
        pert_ops = cur.get("perturbation_ops", {})
        perts = tuple(
            (pname, _apply_perturbation_op(src, op)) for pname, op in pert_ops.items()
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
            baseline_translation_off=off_map.get(sid, ""),
            oracle_hint=str(cur.get("oracle_hint", "")),
            wrong_hint=str(cur.get("wrong_hint", "")),
            mcq_question=str(cur.get("mcq_question", "")),
            mcq_options=tuple(cur.get("mcq_options", ())),
            mcq_correct_index=cur.get("mcq_correct_index"),
            decision_prefix=str(cur.get("decision_prefix", "")),
            correct_continuations=tuple(cur.get("correct_continuations", ())),
            wrong_continuations=tuple(cur.get("wrong_continuations", ())),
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

    # Select deterministic matched passed controls across the exact same failing scenes.
    rng = random.Random(seed)
    controls: list[SemanticCheckCase] = []
    failing_sids = sorted(passed_pool_by_scene.keys())
    if failing_sids and num_matched_controls > 0:
        per_scene_idx = {sid: 0 for sid in failing_sids}
        shuffled_pools = {sid: list(passed_pool_by_scene[sid]) for sid in failing_sids}
        for sid in failing_sids:
            rng.shuffle(shuffled_pools[sid])
        while len(controls) < num_matched_controls:
            progressed = False
            for sid in failing_sids:
                if len(controls) >= num_matched_controls:
                    break
                pos = per_scene_idx[sid]
                if pos < len(shuffled_pools[sid]):
                    controls.append(_build_case(sid, shuffled_pools[sid][pos], is_failure=False))
                    per_scene_idx[sid] = pos + 1
                    progressed = True
            if not progressed:
                break

    return tuple(persistent_cases + controls)
