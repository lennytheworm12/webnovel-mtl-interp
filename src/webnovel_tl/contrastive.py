"""Matched contrastive pair IR, zero-leakage auditor, and sub-factor dataset builders.

Pure-stdlib module (zero torch dependencies) supporting Part 2 probing and sub-factor
disentanglement:
- ``SubFactor.IDIOM_CALQUE``: literal Korean idioms / Hanja calques vs. natural idioms
- ``SubFactor.DIALOGUE_HONORIFIC``: robotic dialogue / awkward honorifics vs. character voice
- ``SubFactor.SYNTAX_RHYTHM``: choppy Korean-order syntax / tense drift vs. fluid rhythm
- ``SubFactor.GENERAL_MTL``: general rough MTL translationese vs. natural literary prose
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Mapping, Sequence

from webnovel_tl.ir import ComparisonDocument, ErrorTag, assert_valid_document
from webnovel_tl.translate import parse_numbered_translation

_PAIR_ID_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_WS_RE = re.compile(r"\s+")
_SOURCE_SECTION_MARKER = "Source Paragraphs:\n"
_MIN_MATCHED_LEN_RATIO = 0.40
_MAX_MATCHED_LEN_RATIO = 2.50


class SubFactor(str, Enum):
    """Translationese sub-factor taxonomy for geometry & disentanglement experiments."""

    IDIOM_CALQUE = "idiom_calque"
    DIALOGUE_HONORIFIC = "dialogue_honorific"
    SYNTAX_RHYTHM = "syntax_rhythm"
    GENERAL_MTL = "general_mtl"


class ContrastiveSplit(str, Enum):
    """Strict train/eval split boundary for probe & CAA fitting."""

    PROBE_TRAIN = "probe_train"
    PROBE_EVAL = "probe_eval"


class ContrastiveVerificationError(ValueError):
    """Raised when contrastive pairs violate structural, balance, or leakage invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Contrastive dataset verification failed ({len(self.violations)} violation(s)): {summary}"
        )


@dataclass(frozen=True)
class ContrastivePair:
    """Semantically matched (raw_ko, bad_en, good_en) contrastive pair."""

    pair_id: str
    split: ContrastiveSplit
    sub_factor: SubFactor
    source: str
    raw_ko: str
    bad_en: str
    good_en: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "contrastive_pair",
            "pair_id": self.pair_id,
            "split": self.split.value,
            "sub_factor": self.sub_factor.value,
            "source": self.source,
            "raw_ko": self.raw_ko,
            "bad_en": self.bad_en,
            "good_en": self.good_en,
            "notes": self.notes,
        }


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def verify_contrastive_pair(
    pair: ContrastivePair,
    *,
    min_len_ratio: float = _MIN_MATCHED_LEN_RATIO,
    max_len_ratio: float = _MAX_MATCHED_LEN_RATIO,
) -> list[str]:
    """Verify structural and semantic-matching invariants on a single ContrastivePair."""
    violations: list[str] = []
    if not pair.pair_id or not _PAIR_ID_RE.fullmatch(pair.pair_id):
        violations.append(
            f"pair_id {pair.pair_id!r} must be non-empty and match ^[A-Za-z0-9._:-]+$"
        )
    if not isinstance(pair.split, ContrastiveSplit):
        violations.append(f"split must be ContrastiveSplit, got {pair.split!r}")
    if not isinstance(pair.sub_factor, SubFactor):
        violations.append(f"sub_factor must be SubFactor, got {pair.sub_factor!r}")
    if not pair.source.strip():
        violations.append(f"{pair.pair_id}: source must be non-empty")
    if not pair.raw_ko.strip():
        violations.append(f"{pair.pair_id}: raw_ko must be non-empty")
    bad_clean = pair.bad_en.strip()
    good_clean = pair.good_en.strip()
    if not bad_clean:
        violations.append(f"{pair.pair_id}: bad_en must be non-empty")
    if not good_clean:
        violations.append(f"{pair.pair_id}: good_en must be non-empty")
    if bad_clean and good_clean:
        if _normalize_text(bad_clean).lower() == _normalize_text(good_clean).lower():
            violations.append(f"{pair.pair_id}: bad_en and good_en must differ")
        ratio = len(bad_clean) / max(1, len(good_clean))
        if not (min_len_ratio <= ratio <= max_len_ratio):
            violations.append(
                f"{pair.pair_id}: bad_en/good_en length ratio {ratio:.2f} outside "
                f"[{min_len_ratio:.2f}, {max_len_ratio:.2f}]"
            )
    return violations


def assert_valid_contrastive_pair(
    pair: ContrastivePair,
    *,
    min_len_ratio: float = _MIN_MATCHED_LEN_RATIO,
    max_len_ratio: float = _MAX_MATCHED_LEN_RATIO,
) -> None:
    """Assert single-pair invariants."""
    violations = verify_contrastive_pair(
        pair, min_len_ratio=min_len_ratio, max_len_ratio=max_len_ratio
    )
    if violations:
        raise ContrastiveVerificationError(violations)


def verify_contrastive_dataset(
    pairs: Sequence[ContrastivePair],
    *,
    min_len_ratio: float = _MIN_MATCHED_LEN_RATIO,
    max_len_ratio: float = _MAX_MATCHED_LEN_RATIO,
) -> list[str]:
    """Verify pair-level and cross-split invariants on a contrastive dataset."""
    violations: list[str] = []
    seen_ids: set[str] = set()
    train_raws: set[str] = set()
    eval_raws: set[str] = set()

    for pair in pairs:
        violations.extend(
            verify_contrastive_pair(
                pair, min_len_ratio=min_len_ratio, max_len_ratio=max_len_ratio
            )
        )
        if pair.pair_id in seen_ids:
            violations.append(f"duplicate pair_id {pair.pair_id!r}")
        seen_ids.add(pair.pair_id)

        norm_ko = _normalize_text(pair.raw_ko)
        if pair.split == ContrastiveSplit.PROBE_TRAIN:
            train_raws.add(norm_ko)
        elif pair.split == ContrastiveSplit.PROBE_EVAL:
            eval_raws.add(norm_ko)

    overlap = train_raws & eval_raws
    if overlap:
        sample = sorted(overlap)[0][:60]
        violations.append(
            f"{len(overlap)} raw_ko text(s) overlap between probe_train and probe_eval "
            f"(e.g. {sample!r})"
        )
    return violations


def assert_valid_contrastive_dataset(
    pairs: Sequence[ContrastivePair],
    *,
    min_len_ratio: float = _MIN_MATCHED_LEN_RATIO,
    max_len_ratio: float = _MAX_MATCHED_LEN_RATIO,
) -> None:
    """Assert dataset-level invariants."""
    violations = verify_contrastive_dataset(
        pairs, min_len_ratio=min_len_ratio, max_len_ratio=max_len_ratio
    )
    if violations:
        raise ContrastiveVerificationError(violations)


def check_no_contrastive_eval_leakage(
    pairs: Sequence[ContrastivePair],
    eval_docs: Sequence[ComparisonDocument],
    *,
    min_substring_chars: int = 20,
) -> list[str]:
    """Check that no contrastive pair's Korean source leaks into any held-out eval document."""
    eval_raws: list[tuple[str, str]] = []
    for doc in eval_docs:
        assert_valid_document(doc)
        for seg in doc.segments:
            norm = _normalize_text(seg.raw)
            if norm:
                eval_raws.append((doc.case_id, norm))

    eval_exact = {norm: case_id for case_id, norm in eval_raws}
    leaks: list[str] = []
    for pair in pairs:
        norm_ko = _normalize_text(pair.raw_ko)
        if norm_ko in eval_exact:
            leaks.append(
                f"{pair.pair_id} exact raw_ko match with eval benchmark {eval_exact[norm_ko]!r}"
            )
            continue
        if len(norm_ko) >= min_substring_chars:
            for case_id, eval_norm in eval_raws:
                if len(eval_norm) >= min_substring_chars and (
                    norm_ko in eval_norm or eval_norm in norm_ko
                ):
                    leaks.append(
                        f"{pair.pair_id} substring overlap with eval benchmark {case_id!r}"
                    )
                    break
    return leaks


def assert_no_contrastive_eval_leakage(
    pairs: Sequence[ContrastivePair],
    eval_docs: Sequence[ComparisonDocument],
) -> None:
    """Raise ContrastiveVerificationError if any eval benchmark segment leaks into pairs."""
    leaks = check_no_contrastive_eval_leakage(pairs, eval_docs)
    if leaks:
        raise ContrastiveVerificationError(leaks)


def dump_contrastive_jsonl(
    pairs: Sequence[ContrastivePair],
    *,
    verify: bool = True,
) -> str:
    """Serialize contrastive pairs to canonical UTF-8 JSONL."""
    if verify:
        assert_valid_contrastive_dataset(pairs)
    lines = [json.dumps(pair.to_dict(), ensure_ascii=False, sort_keys=True) for pair in pairs]
    return "\n".join(lines) + ("\n" if lines else "")


def load_contrastive_jsonl(text: str, *, verify: bool = True) -> list[ContrastivePair]:
    """Parse and verify ContrastivePair records from JSONL text."""
    pairs: list[ContrastivePair] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: malformed JSON ({exc.msg})") from exc
        if not isinstance(obj, dict) or obj.get("type") != "contrastive_pair":
            raise ValueError(f"Line {line_no}: expected type='contrastive_pair'")
        try:
            split = ContrastiveSplit(str(obj["split"]))
            sub_factor = SubFactor(str(obj["sub_factor"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Line {line_no}: invalid split or sub_factor ({exc})") from exc
        pairs.append(
            ContrastivePair(
                pair_id=str(obj.get("pair_id", "")),
                split=split,
                sub_factor=sub_factor,
                source=str(obj.get("source", "")),
                raw_ko=str(obj.get("raw_ko", "")),
                bad_en=str(obj.get("bad_en", "")),
                good_en=str(obj.get("good_en", "")),
                notes=str(obj.get("notes", "")),
            )
        )
    if verify:
        assert_valid_contrastive_dataset(pairs)
    return pairs


def stratified_train_eval_split(
    pairs: Sequence[ContrastivePair],
    *,
    eval_ratio: float = 0.2,
    seed: int = 42,
) -> list[ContrastivePair]:
    """Deterministically assign PROBE_TRAIN / PROBE_EVAL stratified by SubFactor.

    Deduplicates normalized ``raw_ko`` across splits so the exact same Korean sentence can
    never land in both ``probe_train`` and ``probe_eval``.
    """
    if not (0.0 < eval_ratio < 1.0):
        raise ValueError(f"eval_ratio must be in (0, 1), got {eval_ratio}")
    if not pairs:
        return []

    by_factor: dict[SubFactor, list[ContrastivePair]] = {}
    seen_ko: set[str] = set()
    for pair in pairs:
        norm_ko = _normalize_text(pair.raw_ko)
        if norm_ko in seen_ko:
            continue
        seen_ko.add(norm_ko)
        by_factor.setdefault(pair.sub_factor, []).append(pair)

    rng = random.Random(seed)
    assigned: list[ContrastivePair] = []
    for factor in SubFactor:
        group = list(by_factor.get(factor, ()))
        if not group:
            continue
        rng.shuffle(group)
        if len(group) == 1:
            eval_count = 0
        else:
            eval_count = max(1, min(len(group) - 1, int(round(len(group) * eval_ratio))))
        for idx, item in enumerate(group):
            split = ContrastiveSplit.PROBE_EVAL if idx < eval_count else ContrastiveSplit.PROBE_TRAIN
            assigned.append(replace(item, split=split))

    assigned.sort(key=lambda p: (p.split.value, p.sub_factor.value, p.pair_id))
    assert_valid_contrastive_dataset(assigned)
    return assigned


def classify_error_tags_to_subfactor(tags: Sequence[ErrorTag]) -> SubFactor:
    """Map ComparisonDocument segment ErrorTags to the primary translationese SubFactor."""
    tag_set = set(tags)
    if ErrorTag.IDIOM_LITERAL in tag_set:
        return SubFactor.IDIOM_CALQUE
    if ErrorTag.SPEECH_LEVEL in tag_set:
        return SubFactor.DIALOGUE_HONORIFIC
    if ErrorTag.PROSE_STIFFNESS in tag_set or ErrorTag.FORMATTING_SFX in tag_set:
        return SubFactor.SYNTAX_RHYTHM
    return SubFactor.GENERAL_MTL


def extract_curated_pairs_from_document(
    doc: ComparisonDocument,
    *,
    source_label: str | None = None,
    min_len_ratio: float = _MIN_MATCHED_LEN_RATIO,
    max_len_ratio: float = _MAX_MATCHED_LEN_RATIO,
) -> list[ContrastivePair]:
    """Extract matched (raw, mtl, human) contrastive pairs directly from a curated document."""
    assert_valid_document(doc)
    label = source_label or doc.case_id
    out: list[ContrastivePair] = []
    for seg in doc.segments:
        if not seg.mtl or not seg.human:
            continue
        cand = ContrastivePair(
            pair_id=f"{doc.case_id}:{seg.index:04d}",
            split=ContrastiveSplit.PROBE_TRAIN,
            sub_factor=classify_error_tags_to_subfactor(seg.error_tags),
            source=label,
            raw_ko=seg.raw.strip(),
            bad_en=seg.mtl.strip(),
            good_en=seg.human.strip(),
            notes=seg.notes.strip(),
        )
        if not verify_contrastive_pair(
            cand, min_len_ratio=min_len_ratio, max_len_ratio=max_len_ratio
        ):
            out.append(cand)
    return out


@dataclass(frozen=True)
class MatchedGoodSeed:
    """Single clean (raw_ko, good_en) candidate prior to generating a matched bad_en counterpart."""

    seed_id: str
    source: str
    sub_factor: SubFactor
    raw_ko: str
    good_en: str


def extract_good_seeds_from_sft_jsonl(
    text: str,
    *,
    source_to_subfactor: Mapping[str, SubFactor],
    min_ko_chars: int = 18,
    max_ko_chars: int = 240,
    min_en_chars: int = 25,
    max_en_chars: int = 360,
) -> list[MatchedGoodSeed]:
    """Extract clean single-paragraph (raw_ko, good_en) seeds from numbered SFT JSONL records."""
    seeds: list[MatchedGoodSeed] = []
    seen_ko: set[str] = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        src = str(obj.get("source", ""))
        if src not in source_to_subfactor:
            continue
        user_prompt = str(obj.get("user_prompt", ""))
        assistant = str(obj.get("assistant_response", ""))
        if _SOURCE_SECTION_MARKER not in user_prompt:
            continue
        source_block = user_prompt.split(_SOURCE_SECTION_MARKER, 1)[1].strip()
        para_count = int(obj.get("paragraph_count", 0))
        if para_count < 1:
            continue

        ko_lines, ko_warn = parse_numbered_translation(source_block, para_count)
        en_lines, en_warn = parse_numbered_translation(assistant, para_count)
        if ko_warn or en_warn:
            continue

        ex_id = str(obj.get("example_id", "ex"))
        sub_factor = source_to_subfactor[src]
        for idx, (ko, en) in enumerate(zip(ko_lines, en_lines)):
            ko_c = ko.strip()
            en_c = en.strip()
            if not (min_ko_chars <= len(ko_c) <= max_ko_chars):
                continue
            if not (min_en_chars <= len(en_c) <= max_en_chars):
                continue
            norm_ko = _normalize_text(ko_c)
            if norm_ko in seen_ko:
                continue
            seen_ko.add(norm_ko)
            seeds.append(
                MatchedGoodSeed(
                    seed_id=f"{ex_id}:p{idx}",
                    source=src,
                    sub_factor=sub_factor,
                    raw_ko=ko_c,
                    good_en=en_c,
                )
            )
    return seeds


_SUBFACTOR_DEGRADATION_INSTRUCTIONS: dict[SubFactor, str] = {
    SubFactor.IDIOM_CALQUE: (
        "Translate Korean idioms, proverbs, figurative expressions, and Sino-Korean/Hanja terms "
        "over-literally as stiff word-for-word calques (or leave redundant parenthetical glosses "
        "like 'internal energy (inner power)'), while keeping the exact same facts and character names."
    ),
    SubFactor.DIALOGUE_HONORIFIC: (
        "Render dialogue in stiff, robotic machine-translated register: flatten Korean honorifics "
        "awkwardly (e.g., 'Mr.'/'Sir' instead of natural titles, overly stiff 'Please do not...' "
        "for blunt speech, or unnatural dialogue tags like 'spoke to me'), while keeping exact facts."
    ),
    SubFactor.SYNTAX_RHYTHM: (
        "Follow rigid Korean clause order literally in English: choppy stacked clauses, flat "
        "mechanical phrasing, clunky literal connectors ('...who was doing X, did Y, so'), or "
        "awkward historical-present tense drift, while keeping exact facts and names."
    ),
    SubFactor.GENERAL_MTL: (
        "Produce realistic rough webnovel machine-translationese: literal word choices, slightly "
        "clunky syntax, flat tone, and stiff phrasing, while preserving EVERY fact, event, and "
        "character/glossary name from the good English reference."
    ),
}


def build_bad_counterpart_messages(
    seeds: Sequence[MatchedGoodSeed],
    *,
    sub_factor: SubFactor,
) -> tuple[str, str]:
    """Build prompts to synthesize fact-matched, length-matched stiff-MTL counterparts."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    style_directive = _SUBFACTOR_DEGRADATION_INSTRUCTIONS[sub_factor]
    system_prompt = (
        "You are a linguistics researcher creating controlled minimal-pair data to study "
        "'translationese' (stiff machine translation) vs. natural literary English.\n"
        "For each numbered Korean source + natural English reference pair, write ONE stiff, "
        "awkward machine-translated English version (rough MTL) that:\n"
        f"- Focuses on this translationese pattern: {style_directive}\n"
        "- Preserves the EXACT same factual meaning, entities, character names, and proper nouns "
        "(do NOT omit facts, invent facts, or change character names).\n"
        "- Stays within roughly ±20% of the natural English reference's word count.\n"
        "- Remains readable English (stiff/robotic MTL, NOT random gibberish).\n"
        f"- Outputs ONLY numbered lines [1] through [{len(seeds)}] matching 1-to-1, with no commentary."
    )
    items: list[str] = []
    for idx, seed in enumerate(seeds, start=1):
        items.append(f"[{idx}] KO: {seed.raw_ko}\n    GOOD_EN: {seed.good_en}")
    user_prompt = (
        f"Target Translationese Sub-Factor: {sub_factor.value}\n\n"
        "Generate the matched stiff-MTL English counterpart for each pair:\n\n"
        + "\n\n".join(items)
    )
    return system_prompt, user_prompt
