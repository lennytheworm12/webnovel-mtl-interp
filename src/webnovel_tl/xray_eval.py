"""Anti-BS quantitative validation for token-level Translationese X-Ray heatmaps.

Pure-stdlib module operating directly on verified ``XRayDocument`` JSON IRs:
1. Maps deterministic error detectors from ``bench.py`` and ``readability.py`` to exact
   character spans (Hanja paren leaks, untranslated CJK, literal SFX, Romanized SFX,
   dangling conjunctions, elder honorific downgrades, AI slop phrases, unbalanced quotes).
2. Computes token-level AUROC and stiffness lift on error-span tokens vs. clean tokens.
3. Computes confounder correlations (Pearson ``r`` between stiffness and token length,
   punctuation flag, and corpus log token frequency) to prove the direction is not a
   trivial surface-statistics artifact.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from webnovel_tl.interp import XRayDocument, assert_valid_xray_document, compute_auroc

_EN_PAREN_GLOSS_RE = re.compile(r"\b[A-Za-z][A-Za-z'-]*\s*\([A-Za-z][A-Za-z\s'-]{1,24}\)")
_CJK_OR_HANGUL_SPAN_RE = re.compile(r"[\uac00-\ud7a3\u4e00-\u9fff]+")
_LITERAL_SFX_SPAN_RE = re.compile(
    r"(?:^|(?<=[.!?]\s))(?:Startled|Shiver|Flinch|Tremble|Shudder|Gasp|Thump|Stunned)!",
    re.IGNORECASE | re.MULTILINE,
)
_ROMANIZED_SFX_SPAN_RE = re.compile(
    r"(?:\b(?:eung-?aeng|kkulkkeok|kkeol-?kkeol|dugeun|aigo|du-ya)\b"
    r"|\b(?:chuckle|laughs|snicker|sniff|sigh|groan)!)",
    re.IGNORECASE,
)
_DANGLING_CONJ_SPAN_RE = re.compile(r",\s*(?:but|so)\s*\.", re.IGNORECASE)
_ELDER_KO_RE = re.compile(r"(?:할아버지|할머니)")
_MR_MRS_TITLE_SPAN_RE = re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.)\s+[A-Z][A-Za-z'-]*")
_ELDER_EN_RESPECT_RE = re.compile(
    r"\b(?:grandfather|grandpa|grandmother|grandma|old\s+man|old\s+woman|elder)\b",
    re.IGNORECASE,
)
_SLOP_SPAN_RE = re.compile(
    r"\b(?:testament to|couldn't help but|could not help but|sent shivers down"
    r"|unbeknownst to|washed over|breath (?:he|she) didn't know|eyes widened in)\b",
    re.IGNORECASE,
)
_ALPHA_NUM_RE = re.compile(r"[A-Za-z0-9]")


@dataclass(frozen=True)
class ErrorSpan:
    """Character-level deterministic translationese error span in English text."""

    kind: str
    char_start: int
    char_end: int
    matched_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "matched_text": self.matched_text,
        }


def find_deterministic_error_spans(text: str, *, raw_ko: str = "") -> tuple[ErrorSpan, ...]:
    """Locate exact character spans for deterministic translationese / MTL error patterns."""
    if not text:
        return ()

    spans: list[ErrorSpan] = []

    for m in _EN_PAREN_GLOSS_RE.finditer(text):
        spans.append(ErrorSpan("hanja_paren_leak", m.start(), m.end(), m.group(0)))
    for m in _CJK_OR_HANGUL_SPAN_RE.finditer(text):
        spans.append(ErrorSpan("untranslated_cjk", m.start(), m.end(), m.group(0)))
    for m in _LITERAL_SFX_SPAN_RE.finditer(text):
        spans.append(ErrorSpan("literal_sfx", m.start(), m.end(), m.group(0)))
    for m in _ROMANIZED_SFX_SPAN_RE.finditer(text):
        spans.append(ErrorSpan("romanized_sfx", m.start(), m.end(), m.group(0)))
    for m in _DANGLING_CONJ_SPAN_RE.finditer(text):
        spans.append(ErrorSpan("dangling_conjunction", m.start(), m.end(), m.group(0)))
    for m in _SLOP_SPAN_RE.finditer(text):
        spans.append(ErrorSpan("slop_phrase", m.start(), m.end(), m.group(0)))

    if (
        raw_ko
        and _ELDER_KO_RE.search(raw_ko) is not None
        and _ELDER_EN_RESPECT_RE.search(text) is None
    ):
        for m in _MR_MRS_TITLE_SPAN_RE.finditer(text):
            spans.append(ErrorSpan("elder_honorific_downgrade", m.start(), m.end(), m.group(0)))

    if text.count('"') % 2 != 0:
        idx = text.rfind('"')
        spans.append(ErrorSpan("unbalanced_quote", idx, idx + 1, '"'))

    spans.sort(key=lambda sp: (sp.char_start, sp.char_end, sp.kind))
    return tuple(spans)


def compute_pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact Pearson correlation coefficient in [-1, 1] (0.0 on zero variance)."""
    if len(xs) != len(ys):
        raise ValueError(f"xs ({len(xs)}) and ys ({len(ys)}) length mismatch")
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(var_x * var_y)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


@dataclass(frozen=True)
class XRayValidationReport:
    """Quantitative anti-BS validation summary across a set of XRayDocuments."""

    document_count: int
    total_tokens: int
    error_token_count: int
    clean_token_count: int
    error_span_auroc: float | None
    mean_stiffness_error: float | None
    mean_stiffness_clean: float | None
    stiffness_lift: float | None
    corr_token_char_len: float
    corr_is_punctuation: float
    corr_log_token_freq: float
    error_counts_by_kind: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "xray_validation_report",
            "document_count": self.document_count,
            "total_tokens": self.total_tokens,
            "error_token_count": self.error_token_count,
            "clean_token_count": self.clean_token_count,
            "error_span_auroc": self.error_span_auroc,
            "mean_stiffness_error": self.mean_stiffness_error,
            "mean_stiffness_clean": self.mean_stiffness_clean,
            "stiffness_lift": self.stiffness_lift,
            "corr_token_char_len": self.corr_token_char_len,
            "corr_is_punctuation": self.corr_is_punctuation,
            "corr_log_token_freq": self.corr_log_token_freq,
            "error_counts_by_kind": dict(self.error_counts_by_kind),
        }

    def render_markdown(self) -> str:
        """Render a concise Markdown summary suitable for experiment logs and X threads."""
        auroc_s = f"{self.error_span_auroc:.4f}" if self.error_span_auroc is not None else "n/a"
        lift_s = f"{self.stiffness_lift:+.4f}" if self.stiffness_lift is not None else "n/a"
        lines = [
            "## Translationese X-Ray Anti-BS Validation",
            "",
            f"- **Documents / Tokens:** {self.document_count} docs / {self.total_tokens} tokens "
            f"(`{self.error_token_count}` inside deterministic error spans, `{self.clean_token_count}` clean)",
            f"- **Error-Span Token AUROC:** **{auroc_s}** (mean stiffness lift: `{lift_s}`)",
            f"- **Surface Confounder Checks (Pearson r with stiffness):** "
            f"char_len=`{self.corr_token_char_len:+.4f}`, "
            f"is_punct=`{self.corr_is_punctuation:+.4f}`, "
            f"log_freq=`{self.corr_log_token_freq:+.4f}`",
        ]
        if self.error_counts_by_kind:
            breakdown = ", ".join(f"`{k}`={v}" for k, v in self.error_counts_by_kind)
            lines.append(f"- **Deterministic Error Spans Matched:** {breakdown}")
        return "\n".join(lines) + "\n"


def validate_xray_documents(
    docs: Sequence[XRayDocument],
    *,
    raw_ko_by_doc: Mapping[str, str] | None = None,
) -> XRayValidationReport:
    """Validate token stiffness projections against deterministic errors and surface confounders."""
    if not docs:
        raise ValueError("docs must be non-empty")

    token_freq: Counter[str] = Counter()
    for doc in docs:
        assert_valid_xray_document(doc)
        for tok in doc.tokens:
            key = tok.text.strip().lower()
            if key:
                token_freq[key] += 1

    stiffnesses: list[float] = []
    error_labels: list[int] = []
    char_lens: list[float] = []
    punct_flags: list[float] = []
    log_freqs: list[float] = []
    span_kind_counts: Counter[str] = Counter()

    raw_lookup = raw_ko_by_doc or {}
    for doc in docs:
        spans = find_deterministic_error_spans(doc.text, raw_ko=raw_lookup.get(doc.doc_id, ""))
        for sp in spans:
            span_kind_counts[sp.kind] += 1

        for tok in doc.tokens:
            stiffnesses.append(float(tok.stiffness))
            is_err = int(
                any(
                    _spans_overlap(tok.char_start, tok.char_end, sp.char_start, sp.char_end)
                    for sp in spans
                )
            )
            error_labels.append(is_err)
            stripped = tok.text.strip()
            char_lens.append(float(len(stripped)))
            is_punct = 1.0 if (stripped and _ALPHA_NUM_RE.search(stripped) is None) else 0.0
            punct_flags.append(is_punct)
            freq = token_freq.get(stripped.lower(), 1) if stripped else 1
            log_freqs.append(math.log1p(float(freq)))

    err_scores = [s for s, y in zip(stiffnesses, error_labels) if y == 1]
    clean_scores = [s for s, y in zip(stiffnesses, error_labels) if y == 0]

    error_auroc: float | None = None
    mean_err: float | None = None
    mean_clean: float | None = None
    lift: float | None = None
    if err_scores and clean_scores:
        error_auroc = round(compute_auroc(error_labels, stiffnesses), 6)
        mean_err = round(sum(err_scores) / len(err_scores), 6)
        mean_clean = round(sum(clean_scores) / len(clean_scores), 6)
        lift = round(mean_err - mean_clean, 6)
    elif err_scores:
        mean_err = round(sum(err_scores) / len(err_scores), 6)
    elif clean_scores:
        mean_clean = round(sum(clean_scores) / len(clean_scores), 6)

    return XRayValidationReport(
        document_count=len(docs),
        total_tokens=len(stiffnesses),
        error_token_count=len(err_scores),
        clean_token_count=len(clean_scores),
        error_span_auroc=error_auroc,
        mean_stiffness_error=mean_err,
        mean_stiffness_clean=mean_clean,
        stiffness_lift=lift,
        corr_token_char_len=round(compute_pearson_r(stiffnesses, char_lens), 6),
        corr_is_punctuation=round(compute_pearson_r(stiffnesses, punct_flags), 6),
        corr_log_token_freq=round(compute_pearson_r(stiffnesses, log_freqs), 6),
        error_counts_by_kind=tuple(sorted(span_kind_counts.items())),
    )
