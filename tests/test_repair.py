"""Unit tests for webnovel_tl.repair and scripts/run_mtl_repair_colab.py helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from webnovel_tl.ir import (
    ComparisonDocument,
    GlossaryEntry,
    SegmentPair,
    SourceLang,
    dump_jsonl,
)
from webnovel_tl.repair import (
    RepairChunk,
    RepairConfig,
    RepairMode,
    RepairVerificationError,
    assert_valid_repair_chunk,
    build_bilingual_repair_messages,
    build_monolingual_repair_messages,
    build_repair_messages,
    collect_monolingual_draft_issues,
    plan_repair_chunk_spans,
    repair_document,
    repair_paragraphs,
    resolve_document_draft_texts,
    select_monolingual_glossary,
    verify_repair_chunk,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_mtl_repair_colab as mtl_runner  # noqa: E402


class _RecordingBackend:
    """Deterministic fake ChatBackend recording prompts and emitting numbered responses."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._responses = list(responses) if responses is not None else []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self._responses:
            return self._responses.pop(0)
        # Count numbered draft lines in user prompt to return exact 1-to-1 polished lines.
        draft_block = user_prompt.split("Rough MTL Draft:\n", 1)[1].split("\n\n", 1)[0]
        count = len([line for line in draft_block.splitlines() if line.strip()])
        return "\n".join(f"[{i}] Polished line {len(self.calls)}-{i}." for i in range(1, count + 1))


def _sample_doc(*, include_mtl: bool = True) -> ComparisonDocument:
    return ComparisonDocument(
        case_id="repair_sample_v1",
        source_lang=SourceLang.KO,
        genre="fantasy_murim",
        prev_summary="Han Do-jin (male) works at the local escort agency near Magic Tower.",
        glossary=(
            GlossaryEntry(
                source="마탑",
                target="Magic Tower",
                category="organization",
                notes="Mage tower headquarters",
            ),
            GlossaryEntry(
                source="표국",
                target="escort agency",
                category="organization",
                notes="Armed convoy bureau, never courier service",
            ),
            GlossaryEntry(
                source="괴인",
                target="eccentric",
                category="character_type",
                notes="Recluse master, never monster",
            ),
        ),
        segments=(
            SegmentPair(
                index=0,
                raw="마탑의 소식을 기다리는 동안, 그는 표국에서 잡일을 했다.",
                mtl="Waiting for Magic Tower news, he did chores at courier service."
                if include_mtl
                else None,
            ),
            SegmentPair(
                index=1,
                raw="북쪽 능선 너머로 괴인이 나타났다는 소문이 돌았다.",
                mtl="Rumor said a monster appeared over the northern ridge."
                if include_mtl
                else None,
            ),
            SegmentPair(
                index=2,
                raw="오싹! 고요하던 안마당에 한기가 스며들었다.",
                mtl="Shiver! Cold air entered the quiet yard." if include_mtl else None,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_chunk_chars": 0}, "max_chunk_chars"),
        ({"max_chunk_paragraphs": 0}, "max_chunk_paragraphs"),
        ({"rolling_tail_paragraphs": -1}, "rolling_tail_paragraphs"),
        ({"max_monolingual_glossary": -1}, "max_monolingual_glossary"),
    ],
)
def test_repair_config_rejects_invalid_bounds(kwargs: dict[str, int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RepairConfig(**kwargs)


def test_verify_repair_chunk_enforces_mode_invariants() -> None:
    valid_bi = RepairChunk(
        chunk_index=0,
        start_index=0,
        source_paragraphs=("한국어",),
        draft_paragraphs=("Rough English",),
    )
    assert verify_repair_chunk(valid_bi, RepairMode.BILINGUAL) == []
    assert_valid_repair_chunk(valid_bi, RepairMode.BILINGUAL)

    # Bilingual missing source must fail.
    bad_bi = RepairChunk(chunk_index=0, start_index=0, draft_paragraphs=("Only draft",))
    with pytest.raises(RepairVerificationError, match="bilingual chunk requires source_paragraphs"):
        assert_valid_repair_chunk(bad_bi, RepairMode.BILINGUAL)

    # Monolingual carrying source must fail (prevents silent Korean leakage).
    with pytest.raises(RepairVerificationError, match="must not carry source_paragraphs"):
        assert_valid_repair_chunk(valid_bi, RepairMode.MONOLINGUAL)

    valid_mono = RepairChunk(chunk_index=0, start_index=0, draft_paragraphs=("Rough English",))
    assert verify_repair_chunk(valid_mono, RepairMode.MONOLINGUAL) == []
    assert valid_mono.to_dict()["draft_paragraphs"] == ["Rough English"]


def test_bilingual_prompt_includes_source_draft_glossary_and_tail() -> None:
    doc = _sample_doc()
    sys_p, user_p = build_bilingual_repair_messages(
        [doc.segments[0].raw, doc.segments[1].raw],
        [doc.segments[0].mtl or "", doc.segments[1].mtl or ""],
        active_glossary=doc.glossary[:2],
        prev_summary=doc.prev_summary,
        rolling_tail=["Previous polished line."],
        genre=doc.genre,
        draft_issues=["[1] Missing glossary target: render '표국' verbatim as 'escort agency'."],
    )
    assert "Korean-to-English" in sys_p
    assert "Rough Machine Translation (MTL) Draft" in sys_p
    assert "[1] through [2]" in sys_p
    assert "Genre: fantasy_murim" in user_p
    assert "마탑 -> Magic Tower (Mage tower headquarters)" in user_p
    assert "Recent Translated Context" in user_p
    assert "Source Paragraphs:\n[1] " in user_p
    assert "Rough MTL Draft:\n[1] Waiting for Magic Tower news" in user_p
    assert "Automated Checks Flagged in Rough Draft:" in user_p


def test_monolingual_prompt_never_leaks_korean_source_or_glossary_source() -> None:
    doc = _sample_doc()
    sys_p, user_p = build_monolingual_repair_messages(
        [seg.mtl or "" for seg in doc.segments],
        active_glossary=doc.glossary,
        prev_summary=doc.prev_summary,
        rolling_tail=["Prior polished beat."],
        genre=doc.genre,
    )
    assert "English webnovel editor" in sys_p
    assert "Terminology & Character Guide" in user_p
    assert "- Magic Tower [organization] (Mage tower headquarters)" in user_p
    assert "- escort agency [organization] (Armed convoy bureau, never courier service)" in user_p
    assert "Source Paragraphs:" not in user_p
    # Guarantee zero Korean glossary source tokens leak into monolingual prompts.
    for entry in doc.glossary:
        assert entry.source not in sys_p
        assert entry.source not in user_p


def test_select_monolingual_glossary_prioritizes_matches_and_respects_cap() -> None:
    doc = _sample_doc()
    selected = select_monolingual_glossary(
        doc.glossary,
        ["Waiting for Magic Tower news, he did chores at courier service."],
        max_entries=2,
    )
    # "Magic Tower" appears in the draft so it must come first; cap limits to 2 entries.
    assert len(selected) == 2
    assert selected[0].target == "Magic Tower"
    assert selected[1].target == "escort agency"
    assert select_monolingual_glossary(doc.glossary, ["text"], max_entries=0) == ()


def test_collect_monolingual_draft_issues_catches_sfx_quotes_and_cjk() -> None:
    issues = collect_monolingual_draft_issues(
        [
            "Shiver! The yard turned cold.",
            '"Unclosed dialogue line.',
            "His 내공 flared suddenly.",
            "",
        ]
    )
    joined = "\n".join(issues)
    assert "[1] Replace robotic standalone SFX" in joined
    assert "[2] Balance quotation marks" in joined
    assert "[3] Untranslated Korean or CJK" in joined
    assert "[4] Empty draft line" in joined


def test_chunk_spans_identical_across_bilingual_and_monolingual_when_aligned() -> None:
    doc = _sample_doc()
    sources = [s.raw for s in doc.segments]
    drafts = [s.mtl or "" for s in doc.segments]

    bi_spans = plan_repair_chunk_spans(
        drafts,
        source_paragraphs=sources,
        config=RepairConfig(mode=RepairMode.BILINGUAL, max_chunk_paragraphs=2),
    )
    mono_spans = plan_repair_chunk_spans(
        drafts,
        source_paragraphs=sources,
        config=RepairConfig(mode=RepairMode.MONOLINGUAL, max_chunk_paragraphs=2),
    )
    assert bi_spans == mono_spans == [(0, 2), (2, 3)]


def test_repair_document_bilingual_and_monolingual_end_to_end() -> None:
    doc = _sample_doc()
    bi_backend = _RecordingBackend()
    bi_doc, bi_res = repair_document(
        doc,
        bi_backend,
        draft_track="mtl",
        config=RepairConfig(
            mode=RepairMode.BILINGUAL,
            max_chunk_paragraphs=2,
            rolling_tail_paragraphs=2,
            genre=doc.genre,
        ),
    )
    assert bi_res.mode == RepairMode.BILINGUAL
    assert bi_res.chunk_count == 2
    assert bi_res.warnings == ()
    assert [s.candidate for s in bi_doc.segments] == [
        "Polished line 1-1.",
        "Polished line 1-2.",
        "Polished line 2-1.",
    ]
    # Chunk 2 must receive chunk 1's polished outputs in its rolling tail.
    assert "Polished line 1-1.\nPolished line 1-2." in bi_backend.calls[1][1]
    # Active glossary for chunk 1 has 마탑 and 표국, not 괴인; chunk 2 has neither (only seg 2).
    assert "마탑 -> Magic Tower" in bi_backend.calls[0][1]
    assert "괴인 -> eccentric" in bi_backend.calls[0][1]
    assert "Active Glossary" not in bi_backend.calls[1][1]

    mono_backend = _RecordingBackend()
    mono_doc, mono_res = repair_document(
        doc,
        mono_backend,
        draft_track="mtl",
        config=RepairConfig(
            mode=RepairMode.MONOLINGUAL,
            max_chunk_paragraphs=2,
            rolling_tail_paragraphs=2,
            genre=doc.genre,
            include_draft_issues=True,
        ),
    )
    assert mono_res.mode == RepairMode.MONOLINGUAL
    assert mono_res.chunk_count == 2
    assert mono_res.warnings == ()
    assert len(mono_doc.segments) == 3
    # Verify zero Korean leaked into monolingual prompts across both chunks.
    for sys_p, user_p in mono_backend.calls:
        for seg in doc.segments:
            assert seg.raw not in sys_p
            assert seg.raw not in user_p
    # Chunk 2 has "Shiver!" so monolingual draft issues should flag it.
    assert "robotic standalone SFX" in mono_backend.calls[1][1]


def test_repair_document_fails_fast_on_missing_or_mismatched_drafts() -> None:
    doc_no_mtl = _sample_doc(include_mtl=False)
    with pytest.raises(ValueError, match="missing/empty draft segment"):
        resolve_document_draft_texts(doc_no_mtl, draft_track="mtl")

    doc = _sample_doc()
    with pytest.raises(ValueError, match="does not match document segments"):
        resolve_document_draft_texts(doc, draft_texts=["only one"])

    with pytest.raises(ValueError, match="empty draft segment"):
        resolve_document_draft_texts(doc, draft_texts=["ok", "   ", "ok"])


def test_repair_paragraphs_handles_empty_input_and_records_parse_warnings() -> None:
    backend = _RecordingBackend(["unformatted single line"])
    empty_res = repair_paragraphs([], backend, source_paragraphs=[])
    assert empty_res.translations == ()
    assert empty_res.chunk_count == 0
    assert backend.calls == []

    res = repair_paragraphs(
        ["Draft 1.", "Draft 2."],
        backend,
        config=RepairConfig(mode=RepairMode.MONOLINGUAL),
    )
    assert len(res.translations) == 2
    assert len(res.warnings) == 1
    assert "Chunk 0:" in res.warnings[0]


def test_build_repair_messages_validates_chunk() -> None:
    bad_chunk = RepairChunk(
        chunk_index=-1,
        start_index=0,
        draft_paragraphs=("Draft.",),
    )
    with pytest.raises(RepairVerificationError, match="chunk_index"):
        build_repair_messages(bad_chunk, mode=RepairMode.MONOLINGUAL)


def test_colab_runner_plan_and_draft_alignment(tmp_path: Path) -> None:
    doc = _sample_doc()
    pack_dir = tmp_path / "pack"
    draft_dir = tmp_path / "drafts"
    out_dir = tmp_path / "out"
    pack_dir.mkdir()
    draft_dir.mkdir()

    ref_file = pack_dir / "case_a.jsonl"
    ref_file.write_text(dump_jsonl(doc), encoding="utf-8")
    manifest = {
        "pack_id": "test_pack",
        "cases": [
            {
                "case_id": doc.case_id,
                "file": "case_a.jsonl",
                "rolling_tail_paragraphs": 3,
            }
        ],
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # External NLLB-like draft file stores rough translation in `candidate`.
    draft_doc = ComparisonDocument(
        case_id=doc.case_id,
        source_lang=doc.source_lang,
        segments=tuple(
            SegmentPair(index=s.index, raw=s.raw, candidate=f"NLLB draft {s.index}")
            for s in doc.segments
        ),
    )
    draft_path = draft_dir / f"{doc.case_id}_nllb_200_distilled_600m.jsonl"
    draft_path.write_text(dump_jsonl(draft_doc), encoding="utf-8")

    modes = mtl_runner.parse_modes("from_scratch,bilingual,monolingual")
    assert modes == ("from_scratch", "bilingual", "monolingual")

    jobs = mtl_runner.plan_repair_jobs(
        modes=modes,
        model_slug="gemma_4_e4b_it",
        output_dir=out_dir,
        pack_dir=pack_dir,
        draft_dir=draft_dir,
        draft_label="nllb",
    )
    assert len(jobs) == 3
    assert jobs[0].output_path.name == f"{doc.case_id}_gemma_4_e4b_it_from_scratch.jsonl"
    assert jobs[1].output_path.name == f"{doc.case_id}_gemma_4_e4b_it_bilingual_nllb.jsonl"
    assert jobs[2].output_path.name == f"{doc.case_id}_gemma_4_e4b_it_monolingual_nllb.jsonl"
    assert jobs[0].draft_path is None
    assert jobs[1].draft_path == draft_path

    drafts = mtl_runner.load_aligned_draft_texts(
        doc, draft_path=draft_path, draft_track="candidate"
    )
    assert drafts == ("NLLB draft 0", "NLLB draft 1", "NLLB draft 2")

    with pytest.raises(ValueError, match="Unsupported mode"):
        mtl_runner.parse_modes("invalid_mode")
