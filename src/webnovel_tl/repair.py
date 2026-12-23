"""Pure-stdlib MTL-Repair prompt builders and chunked repair orchestrator.

Supports two explicit decoding modes over a rough machine-translation (MTL) draft:
- ``RepairMode.BILINGUAL``: ``(raw_source + rough_mtl + glossary + rolling_tail) -> English``
- ``RepairMode.MONOLINGUAL``: ``(rough_mtl + English-only glossary + rolling_tail) -> English``

This module has zero PyTorch/ML dependencies and depends only on lower-layer
``webnovel_tl.ir`` and ``webnovel_tl.translate`` primitives.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal, Sequence

from webnovel_tl.bench import (
    detect_literal_sfx,
    detect_repetition_loop,
    detect_untranslated_cjk,
)
from webnovel_tl.ir import (
    ComparisonDocument,
    GlossaryEntry,
    SourceLang,
    assert_valid_document,
)
from webnovel_tl.readability import detect_unbalanced_quotes
from webnovel_tl.translate import (
    ChatBackend,
    chunk_paragraphs,
    collect_draft_issues,
    filter_active_glossary,
    parse_numbered_translation,
)

DraftTrackName = Literal["mtl", "candidate", "human"]


class RepairMode(str, Enum):
    """Decoding mode for repairing a rough machine-translation draft."""

    BILINGUAL = "bilingual"
    MONOLINGUAL = "monolingual"


class RepairVerificationError(ValueError):
    """Raised when a repair chunk or configuration violates structural invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Repair IR verification failed ({len(self.violations)} violation(s)): {summary}"
        )


@dataclass(frozen=True)
class RepairConfig:
    """Bounded chunking, context, and prompt configuration for MTL-Repair."""

    mode: RepairMode = RepairMode.BILINGUAL
    max_chunk_chars: int = 1200
    max_chunk_paragraphs: int = 8
    rolling_tail_paragraphs: int = 3
    source_lang: SourceLang = SourceLang.KO
    genre: str = ""
    concise_thinking_hint: bool = False
    include_draft_issues: bool = False
    max_monolingual_glossary: int = 40

    def __post_init__(self) -> None:
        if not isinstance(self.mode, RepairMode):
            raise ValueError(f"mode must be a RepairMode, got {self.mode!r}")
        if self.max_chunk_chars < 1:
            raise ValueError(f"max_chunk_chars must be >= 1, got {self.max_chunk_chars}")
        if self.max_chunk_paragraphs < 1:
            raise ValueError(
                f"max_chunk_paragraphs must be >= 1, got {self.max_chunk_paragraphs}"
            )
        if self.rolling_tail_paragraphs < 0:
            raise ValueError(
                f"rolling_tail_paragraphs must be >= 0, got {self.rolling_tail_paragraphs}"
            )
        if self.max_monolingual_glossary < 0:
            raise ValueError(
                f"max_monolingual_glossary must be >= 0, got {self.max_monolingual_glossary}"
            )


@dataclass(frozen=True)
class RepairChunk:
    """Explicit chunk IR passed from planning to prompt rendering."""

    chunk_index: int
    start_index: int
    draft_paragraphs: tuple[str, ...]
    source_paragraphs: tuple[str, ...] = ()
    active_glossary: tuple[GlossaryEntry, ...] = ()
    rolling_tail: tuple[str, ...] = ()
    draft_issues: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk state for deterministic inspection and diffing."""
        return {
            "chunk_index": self.chunk_index,
            "start_index": self.start_index,
            "draft_paragraphs": list(self.draft_paragraphs),
            "source_paragraphs": list(self.source_paragraphs),
            "active_glossary": [
                {
                    "source": g.source,
                    "target": g.target,
                    "category": g.category,
                    "notes": g.notes,
                }
                for g in self.active_glossary
            ],
            "rolling_tail": list(self.rolling_tail),
            "draft_issues": list(self.draft_issues),
        }


@dataclass(frozen=True)
class RepairResult:
    """Outcome of repairing an ordered sequence of rough MTL paragraphs."""

    mode: RepairMode
    translations: tuple[str, ...]
    chunk_count: int
    warnings: tuple[str, ...]


def verify_repair_chunk(chunk: RepairChunk, mode: RepairMode) -> list[str]:
    """Verify structural invariants of a RepairChunk for the specified RepairMode."""
    violations: list[str] = []
    if chunk.chunk_index < 0:
        violations.append(f"chunk_index must be >= 0, got {chunk.chunk_index}")
    if chunk.start_index < 0:
        violations.append(f"start_index must be >= 0, got {chunk.start_index}")
    if not chunk.draft_paragraphs:
        violations.append("draft_paragraphs must be non-empty")

    if mode == RepairMode.BILINGUAL:
        if len(chunk.source_paragraphs) != len(chunk.draft_paragraphs):
            violations.append(
                f"bilingual chunk requires source_paragraphs ({len(chunk.source_paragraphs)}) "
                f"to match draft_paragraphs ({len(chunk.draft_paragraphs)})"
            )
    elif mode == RepairMode.MONOLINGUAL:
        if chunk.source_paragraphs:
            violations.append(
                "monolingual chunk must not carry source_paragraphs (prevents source leakage)"
            )
    else:
        violations.append(f"unsupported RepairMode: {mode!r}")

    return violations


def assert_valid_repair_chunk(chunk: RepairChunk, mode: RepairMode) -> None:
    """Raise RepairVerificationError if chunk violates mode invariants."""
    violations = verify_repair_chunk(chunk, mode)
    if violations:
        raise RepairVerificationError(violations)


def select_monolingual_glossary(
    glossary: Sequence[GlossaryEntry],
    draft_paragraphs: Sequence[str],
    *,
    max_entries: int = 40,
) -> tuple[GlossaryEntry, ...]:
    """Select bounded English-side glossary entries without touching source language text.

    Entries whose English target already appears in the draft are prioritized first,
    followed by remaining document glossary entries (essential when MTL mistranslated a
    glossary term, e.g. 'courier service' instead of 'escort agency').
    """
    if max_entries < 0:
        raise ValueError(f"max_entries must be >= 0, got {max_entries}")
    if not glossary or max_entries == 0:
        return ()

    joined_lower = "\n".join(draft_paragraphs).lower()
    matched: list[GlossaryEntry] = []
    remaining: list[GlossaryEntry] = []
    for entry in glossary:
        if entry.target.strip() and entry.target.lower() in joined_lower:
            matched.append(entry)
        else:
            remaining.append(entry)
    return tuple((matched + remaining)[:max_entries])


def collect_monolingual_draft_issues(draft_paragraphs: Sequence[str]) -> tuple[str, ...]:
    """Run source-free Layer 1 checks on an English rough MTL chunk."""
    issues: list[str] = []
    for idx, draft in enumerate(draft_paragraphs, start=1):
        clean = draft.strip()
        if not clean:
            issues.append(f"[{idx}] Empty draft line; reconstruct smoothly from surrounding context.")
            continue
        if detect_untranslated_cjk(clean):
            issues.append(f"[{idx}] Untranslated Korean or CJK characters leaked into draft.")
        if detect_literal_sfx(clean):
            issues.append(f"[{idx}] Replace robotic standalone SFX cue with natural English prose.")
        if detect_repetition_loop(clean):
            issues.append(f"[{idx}] Remove repeated syllable or phrase loop.")
        if detect_unbalanced_quotes(clean):
            issues.append(f"[{idx}] Balance quotation marks cleanly.")
    return tuple(issues)


def _format_bilingual_glossary(entries: Sequence[GlossaryEntry]) -> str:
    lines: list[str] = []
    for entry in entries:
        line = f"- {entry.source} -> {entry.target}"
        if entry.notes.strip():
            line += f" ({entry.notes.strip()})"
        lines.append(line)
    return "Active Glossary (use exact targets):\n" + "\n".join(lines)


def _format_monolingual_glossary(entries: Sequence[GlossaryEntry]) -> str:
    lines: list[str] = []
    for entry in entries:
        parts = [f"- {entry.target}"]
        if entry.category.strip():
            parts.append(f"[{entry.category.strip()}]")
        if entry.notes.strip():
            parts.append(f"({entry.notes.strip()})")
        lines.append(" ".join(parts))
    return (
        "Terminology & Character Guide (use these exact English names/terms; "
        "fix any rough-draft mistranslations that match the descriptions):\n"
        + "\n".join(lines)
    )


def build_bilingual_repair_messages(
    source_paragraphs: Sequence[str],
    draft_paragraphs: Sequence[str],
    *,
    active_glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    rolling_tail: Sequence[str] = (),
    source_lang: SourceLang = SourceLang.KO,
    genre: str = "",
    concise_thinking_hint: bool = False,
    draft_issues: Sequence[str] = (),
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for Bilingual MTL-Repair (source + rough MTL)."""
    if not source_paragraphs:
        raise ValueError("source_paragraphs must be non-empty")
    if len(source_paragraphs) != len(draft_paragraphs):
        raise ValueError(
            f"source_paragraphs ({len(source_paragraphs)}) and "
            f"draft_paragraphs ({len(draft_paragraphs)}) length mismatch"
        )

    lang_label = "Korean" if source_lang == SourceLang.KO else "Chinese"
    concise_rule = (
        "\n- Keep internal reasoning concise (under ~150 words): note only MTL errors, "
        "dropped clauses, ambiguous pronouns/honorifics, or idioms, then immediately emit the numbered lines."
        if concise_thinking_hint
        else ""
    )
    system_prompt = (
        f"You are an expert literary {lang_label}-to-English webnovel translator and editor.\n"
        "You are given numbered Source Paragraphs alongside a Rough Machine Translation (MTL) Draft.\n"
        "Produce polished, publication-grade English webnovel prose.\n"
        "Rules:\n"
        "- Treat the Rough MTL Draft ONLY as a rough aid—never copy its stiff syntax, literal calques, "
        "or mistranslations. Verify every clause against the source and fix all omissions, hallucinations, "
        "wrong idioms, and wrong pronouns.\n"
        "- Maintain consistent narrative past tense unless the context clearly uses present tense.\n"
        "- Preserve character age, honorifics, and social register accurately "
        "(e.g., '할아버지' -> Grandfather/Old Man, not 'Mr.'; polite vs. blunt dialogue).\n"
        "- Remove leaked Hanja or duplicate parenthetical glosses, robotic one-word SFX lines, "
        "and dangling conjunction endings.\n"
        "- Follow every Active Glossary mapping verbatim whenever that term appears.\n"
        f"- Output ONLY numbered lines [1] through [{len(source_paragraphs)}] matching the input "
        "paragraphs 1-to-1, with no extra commentary."
        f"{concise_rule}"
    )

    sections: list[str] = []
    if genre.strip():
        sections.append(f"Genre: {genre.strip()}")
    if prev_summary.strip():
        sections.append(f"Story Context Summary:\n{prev_summary.strip()}")
    if active_glossary:
        sections.append(_format_bilingual_glossary(active_glossary))
    if rolling_tail:
        tail_lines = [line for line in rolling_tail if line.strip()]
        if tail_lines:
            sections.append(
                "Recent Translated Context (for continuity only; do NOT re-translate):\n"
                + "\n".join(tail_lines)
            )

    numbered_source = "\n".join(
        f"[{idx}] {para}" for idx, para in enumerate(source_paragraphs, start=1)
    )
    numbered_draft = "\n".join(
        f"[{idx}] {draft}" for idx, draft in enumerate(draft_paragraphs, start=1)
    )
    sections.append(f"Source Paragraphs:\n{numbered_source}")
    sections.append(f"Rough MTL Draft:\n{numbered_draft}")

    clean_issues = [item.strip() for item in draft_issues if item and item.strip()]
    if clean_issues:
        sections.append(
            "Automated Checks Flagged in Rough Draft:\n"
            + "\n".join(f"- {item}" for item in clean_issues)
        )

    return system_prompt, "\n\n".join(sections)


def build_monolingual_repair_messages(
    draft_paragraphs: Sequence[str],
    *,
    active_glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    rolling_tail: Sequence[str] = (),
    genre: str = "",
    concise_thinking_hint: bool = False,
    draft_issues: Sequence[str] = (),
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for Monolingual MTL-Repair (English draft only)."""
    if not draft_paragraphs:
        raise ValueError("draft_paragraphs must be non-empty")

    concise_rule = (
        "\n- Keep internal reasoning concise (under ~150 words): briefly note stiff phrasing, "
        "broken pronouns, or terminology fixes, then immediately emit the numbered lines."
        if concise_thinking_hint
        else ""
    )
    system_prompt = (
        "You are an expert literary English webnovel editor specializing in polishing rough "
        "machine-translated (MTL) fiction into natural, publication-grade English prose.\n"
        "Rules:\n"
        "- Rewrite stiff translationese, broken grammar, literal calques, and awkward phrasing "
        "into smooth, vivid English webnovel prose with natural dialogue and sentence rhythm.\n"
        "- Preserve every factual story beat, action, and line of dialogue from the Rough MTL Draft "
        "without dropping events or inventing unrelated plot details.\n"
        "- Maintain consistent narrative past tense, balanced quotation marks, and accurate "
        "character pronouns/genders using the Story Context Summary and Recent Polished Context.\n"
        "- Replace robotic standalone sound effects ('Startled!', 'Shiver!'), leaked foreign characters, "
        "or duplicate parenthetical glosses with clean English prose.\n"
        "- Follow every name and term in the Terminology & Character Guide verbatim, replacing obvious "
        "rough-draft mistranslations that refer to those terms.\n"
        f"- Output ONLY numbered lines [1] through [{len(draft_paragraphs)}] matching the input "
        "paragraphs 1-to-1, with no extra commentary."
        f"{concise_rule}"
    )

    sections: list[str] = []
    if genre.strip():
        sections.append(f"Genre: {genre.strip()}")
    if prev_summary.strip():
        sections.append(f"Story Context Summary:\n{prev_summary.strip()}")
    if active_glossary:
        sections.append(_format_monolingual_glossary(active_glossary))
    if rolling_tail:
        tail_lines = [line for line in rolling_tail if line.strip()]
        if tail_lines:
            sections.append(
                "Recent Polished Context (for continuity only; do NOT re-edit):\n"
                + "\n".join(tail_lines)
            )

    numbered_draft = "\n".join(
        f"[{idx}] {draft}" for idx, draft in enumerate(draft_paragraphs, start=1)
    )
    sections.append(f"Rough MTL Draft:\n{numbered_draft}")

    clean_issues = [item.strip() for item in draft_issues if item and item.strip()]
    if clean_issues:
        sections.append(
            "Automated Checks Flagged in Rough Draft:\n"
            + "\n".join(f"- {item}" for item in clean_issues)
        )

    return system_prompt, "\n\n".join(sections)


def build_repair_messages(
    chunk: RepairChunk,
    *,
    mode: RepairMode,
    prev_summary: str = "",
    source_lang: SourceLang = SourceLang.KO,
    genre: str = "",
    concise_thinking_hint: bool = False,
) -> tuple[str, str]:
    """Validate RepairChunk invariants and render mode-appropriate (system, user) prompts."""
    assert_valid_repair_chunk(chunk, mode)
    if mode == RepairMode.BILINGUAL:
        return build_bilingual_repair_messages(
            chunk.source_paragraphs,
            chunk.draft_paragraphs,
            active_glossary=chunk.active_glossary,
            prev_summary=prev_summary,
            rolling_tail=chunk.rolling_tail,
            source_lang=source_lang,
            genre=genre,
            concise_thinking_hint=concise_thinking_hint,
            draft_issues=chunk.draft_issues,
        )
    return build_monolingual_repair_messages(
        chunk.draft_paragraphs,
        active_glossary=chunk.active_glossary,
        prev_summary=prev_summary,
        rolling_tail=chunk.rolling_tail,
        genre=genre,
        concise_thinking_hint=concise_thinking_hint,
        draft_issues=chunk.draft_issues,
    )


def plan_repair_chunk_spans(
    draft_paragraphs: Sequence[str],
    *,
    source_paragraphs: Sequence[str] | None = None,
    config: RepairConfig = RepairConfig(),
) -> list[tuple[int, int]]:
    """Compute contiguous (start, end) chunk index spans.

    When ``source_paragraphs`` is supplied, spans are derived from ``source_paragraphs`` so
    chunk boundaries stay identical across From-Scratch, Bilingual, and Monolingual modes.
    """
    if not draft_paragraphs:
        return []
    if source_paragraphs is not None and len(source_paragraphs) != len(draft_paragraphs):
        raise ValueError(
            f"source_paragraphs ({len(source_paragraphs)}) and "
            f"draft_paragraphs ({len(draft_paragraphs)}) length mismatch"
        )
    if config.mode == RepairMode.BILINGUAL and source_paragraphs is None:
        raise ValueError("BILINGUAL repair mode requires source_paragraphs")

    basis = source_paragraphs if source_paragraphs is not None else draft_paragraphs
    chunks = chunk_paragraphs(
        basis,
        max_chars=config.max_chunk_chars,
        max_paragraphs=config.max_chunk_paragraphs,
    )
    return [(start_idx, start_idx + len(items)) for start_idx, items in chunks]


def repair_paragraphs(
    draft_paragraphs: Sequence[str],
    backend: ChatBackend,
    *,
    source_paragraphs: Sequence[str] | None = None,
    glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    config: RepairConfig = RepairConfig(),
    initial_rolling_tail: Sequence[str] = (),
) -> RepairResult:
    """Repair rough MTL paragraphs in bounded chunks with rolling polished context."""
    if not draft_paragraphs:
        return RepairResult(
            mode=config.mode,
            translations=(),
            chunk_count=0,
            warnings=(),
        )

    spans = plan_repair_chunk_spans(
        draft_paragraphs,
        source_paragraphs=source_paragraphs,
        config=config,
    )

    all_translations: list[str] = []
    warnings: list[str] = []
    rolling_tail: list[str] = (
        [t.strip() for t in initial_rolling_tail if t and t.strip()][
            -config.rolling_tail_paragraphs :
        ]
        if config.rolling_tail_paragraphs > 0
        else []
    )

    for chunk_idx, (start_idx, end_idx) in enumerate(spans):
        draft_chunk = tuple(draft_paragraphs[start_idx:end_idx])
        if config.mode == RepairMode.BILINGUAL:
            assert source_paragraphs is not None
            src_chunk = tuple(source_paragraphs[start_idx:end_idx])
            active_glossary = filter_active_glossary(glossary, src_chunk)
            issues = (
                collect_draft_issues(
                    src_chunk,
                    draft_chunk,
                    active_glossary,
                    prev_tail=rolling_tail,
                )
                if config.include_draft_issues
                else ()
            )
        else:
            src_chunk = ()
            active_glossary = select_monolingual_glossary(
                glossary,
                draft_chunk,
                max_entries=config.max_monolingual_glossary,
            )
            issues = (
                collect_monolingual_draft_issues(draft_chunk)
                if config.include_draft_issues
                else ()
            )

        chunk_ir = RepairChunk(
            chunk_index=chunk_idx,
            start_index=start_idx,
            draft_paragraphs=draft_chunk,
            source_paragraphs=src_chunk,
            active_glossary=active_glossary,
            rolling_tail=tuple(rolling_tail),
            draft_issues=issues,
        )
        system_prompt, user_prompt = build_repair_messages(
            chunk_ir,
            mode=config.mode,
            prev_summary=prev_summary,
            source_lang=config.source_lang,
            genre=config.genre,
            concise_thinking_hint=config.concise_thinking_hint,
        )
        raw_response = backend.complete(system_prompt, user_prompt)
        chunk_translations, chunk_warnings = parse_numbered_translation(
            raw_response, len(draft_chunk)
        )
        for warning in chunk_warnings:
            warnings.append(f"Chunk {chunk_idx}: {warning}")

        all_translations.extend(chunk_translations)
        if config.rolling_tail_paragraphs > 0:
            non_empty = [t for t in chunk_translations if t.strip()]
            rolling_tail = (rolling_tail + non_empty)[-config.rolling_tail_paragraphs :]
        else:
            rolling_tail = []

    assert len(all_translations) == len(draft_paragraphs)
    return RepairResult(
        mode=config.mode,
        translations=tuple(all_translations),
        chunk_count=len(spans),
        warnings=tuple(warnings),
    )


def resolve_document_draft_texts(
    doc: ComparisonDocument,
    *,
    draft_texts: Sequence[str] | None = None,
    draft_track: DraftTrackName = "mtl",
) -> tuple[str, ...]:
    """Extract and validate 1-to-1 rough MTL drafts for every segment of a document."""
    assert_valid_document(doc)
    if draft_texts is not None:
        if len(draft_texts) != len(doc.segments):
            raise ValueError(
                f"draft_texts length ({len(draft_texts)}) does not match "
                f"document segments ({len(doc.segments)}) for {doc.case_id!r}"
            )
        resolved = tuple(str(t) for t in draft_texts)
    else:
        if draft_track not in {"mtl", "candidate", "human"}:
            raise ValueError(f"Unsupported draft_track: {draft_track!r}")
        raw_vals: list[str] = []
        missing_indices: list[int] = []
        for seg in doc.segments:
            val = getattr(seg, draft_track)
            if val is None or not str(val).strip():
                missing_indices.append(seg.index)
                raw_vals.append("")
            else:
                raw_vals.append(str(val))
        if missing_indices:
            raise ValueError(
                f"Document {doc.case_id!r} track {draft_track!r} has "
                f"{len(missing_indices)} missing/empty draft segment(s): {missing_indices[:5]}"
            )
        resolved = tuple(raw_vals)

    empty_indices = [idx for idx, text in enumerate(resolved) if not text.strip()]
    if empty_indices:
        raise ValueError(
            f"Document {doc.case_id!r} has {len(empty_indices)} empty draft segment(s): "
            f"{empty_indices[:5]}"
        )
    return resolved


def repair_document(
    doc: ComparisonDocument,
    backend: ChatBackend,
    *,
    draft_texts: Sequence[str] | None = None,
    draft_track: DraftTrackName = "mtl",
    config: RepairConfig | None = None,
    align_monolingual_chunks_to_source: bool = True,
) -> tuple[ComparisonDocument, RepairResult]:
    """Repair all segments of a verified ComparisonDocument into its candidate track."""
    assert_valid_document(doc)
    effective_config = (
        config
        if config is not None
        else RepairConfig(source_lang=doc.source_lang, genre=doc.genre)
    )
    resolved_drafts = resolve_document_draft_texts(
        doc,
        draft_texts=draft_texts,
        draft_track=draft_track,
    )
    source_paras: Sequence[str] | None
    if effective_config.mode == RepairMode.BILINGUAL or align_monolingual_chunks_to_source:
        source_paras = [seg.raw for seg in doc.segments]
    else:
        source_paras = None

    result = repair_paragraphs(
        resolved_drafts,
        backend,
        source_paragraphs=source_paras,
        glossary=doc.glossary,
        prev_summary=doc.prev_summary,
        config=effective_config,
    )
    updated_segments = tuple(
        replace(seg, candidate=repaired)
        for seg, repaired in zip(doc.segments, result.translations)
    )
    updated_doc = replace(doc, segments=updated_segments)
    assert_valid_document(updated_doc)
    return updated_doc, result
