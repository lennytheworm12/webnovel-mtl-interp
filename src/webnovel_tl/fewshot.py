"""Zero-leakage 20-shot contrastive prompting baseline (AxBench / arXiv:2505.16612 yardstick).

Pure-stdlib module (zero torch dependencies) providing:
- Explicit verified JSON IRs (``FewShotExample``, ``FewShotPack``)
- Stratified selection strictly from ``ContrastiveSplit.PROBE_TRAIN`` with an explicit
  zero-leakage guard against held-out eval/benchmark Korean strings
- ``build_fewshot_translation_messages`` supporting both ``direct`` (KO -> Natural EN) and
  ``contrastive`` (KO -> Stiff MTL [Avoid] -> Natural EN [Prefer]) 20-shot prompts while
  keeping the exact ``[1]..[N]`` paragraph schema of ``translate.py`` intact.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
import re
from typing import Any, Literal, Sequence

from webnovel_tl.contrastive import ContrastivePair, ContrastiveSplit, SubFactor
from webnovel_tl.ir import GlossaryEntry
from webnovel_tl.translate import build_translation_messages

FewShotMode = Literal["direct", "contrastive"]
_WS_RE = re.compile(r"\s+")


class FewShotVerificationError(ValueError):
    """Raised when a FewShotPack violates structural or leakage invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"FewShotPack verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


@dataclass(frozen=True)
class FewShotExample:
    """Single verified Korean->English style demonstration example."""

    pair_id: str
    sub_factor: str
    raw_ko: str
    bad_en: str
    good_en: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "sub_factor": self.sub_factor,
            "raw_ko": self.raw_ko,
            "bad_en": self.bad_en,
            "good_en": self.good_en,
        }


@dataclass(frozen=True)
class FewShotPack:
    """Verified JSON IR holding a frozen stratified few-shot demonstration pack."""

    pack_id: str
    mode: FewShotMode
    seed: int
    examples: tuple[FewShotExample, ...]

    def to_dict(self) -> dict[str, Any]:
        assert_valid_fewshot_pack(self)
        return {
            "type": "fewshot_pack",
            "pack_id": self.pack_id,
            "mode": self.mode,
            "seed": self.seed,
            "num_shots": len(self.examples),
            "examples": [ex.to_dict() for ex in self.examples],
        }


def verify_fewshot_pack(pack: FewShotPack) -> list[str]:
    violations: list[str] = []
    if not pack.pack_id.strip():
        violations.append("pack_id must be non-empty")
    if pack.mode not in ("direct", "contrastive"):
        violations.append(f"mode must be 'direct' or 'contrastive', got {pack.mode!r}")
    if not pack.examples:
        violations.append("examples must be non-empty")
    seen_ids: set[str] = set()
    seen_ko: set[str] = set()
    for ex in pack.examples:
        if not ex.pair_id.strip():
            violations.append("example pair_id must be non-empty")
        if ex.pair_id in seen_ids:
            violations.append(f"duplicate pair_id {ex.pair_id!r}")
        seen_ids.add(ex.pair_id)
        ko_n = _norm(ex.raw_ko)
        if not ko_n:
            violations.append(f"{ex.pair_id}: raw_ko must be non-empty")
        elif ko_n in seen_ko:
            violations.append(f"{ex.pair_id}: duplicate raw_ko in fewshot pack")
        seen_ko.add(ko_n)
        if not ex.good_en.strip():
            violations.append(f"{ex.pair_id}: good_en must be non-empty")
        if pack.mode == "contrastive" and not ex.bad_en.strip():
            violations.append(f"{ex.pair_id}: bad_en must be non-empty in contrastive mode")
    return violations


def assert_valid_fewshot_pack(pack: FewShotPack) -> None:
    violations = verify_fewshot_pack(pack)
    if violations:
        raise FewShotVerificationError(violations)


def dump_fewshot_pack_json(pack: FewShotPack) -> str:
    return json.dumps(pack.to_dict(), ensure_ascii=False, indent=2) + "\n"


def load_fewshot_pack_json(text: str) -> FewShotPack:
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "fewshot_pack":
        raise FewShotVerificationError(["JSON root must have type='fewshot_pack'"])
    examples = tuple(
        FewShotExample(
            pair_id=str(e["pair_id"]),
            sub_factor=str(e["sub_factor"]),
            raw_ko=str(e["raw_ko"]),
            bad_en=str(e.get("bad_en", "")),
            good_en=str(e["good_en"]),
        )
        for e in raw.get("examples", ())
    )
    pack = FewShotPack(
        pack_id=str(raw["pack_id"]),
        mode=str(raw["mode"]),  # type: ignore[arg-type]
        seed=int(raw.get("seed", 42)),
        examples=examples,
    )
    assert_valid_fewshot_pack(pack)
    return pack


def select_balanced_fewshot_pack(
    pairs: Sequence[ContrastivePair],
    *,
    n_shots: int = 20,
    mode: FewShotMode = "direct",
    seed: int = 42,
    exclude_raw_texts: Sequence[str] = (),
    pack_id: str | None = None,
) -> FewShotPack:
    """Select a stratified ``n_shots`` pack strictly from ``PROBE_TRAIN`` with zero eval overlap."""
    if n_shots < 1:
        raise ValueError(f"n_shots must be >= 1, got {n_shots}")
    excluded = {_norm(t) for t in exclude_raw_texts if _norm(t)}

    # Strictly restrict to PROBE_TRAIN and filter out any excluded eval/benchmark Korean strings.
    eligible = [
        p
        for p in pairs
        if p.split == ContrastiveSplit.PROBE_TRAIN and _norm(p.raw_ko) not in excluded
    ]
    if len(eligible) < n_shots:
        raise FewShotVerificationError(
            [f"Need {n_shots} eligible PROBE_TRAIN pairs after exclusion, found {len(eligible)}"]
        )

    rng = random.Random(seed)
    by_sf: dict[str, list[ContrastivePair]] = {}
    for sf in SubFactor:
        bucket = [p for p in eligible if p.sub_factor == sf]
        rng.shuffle(bucket)
        if bucket:
            by_sf[sf.value] = bucket

    selected: list[ContrastivePair] = []
    seen_ko: set[str] = set()
    sf_keys = list(by_sf.keys())

    # Round-robin across sub-factors for balanced coverage of idiom/dialogue/syntax/general.
    while len(selected) < n_shots:
        progressed = False
        for key in sf_keys:
            if len(selected) >= n_shots:
                break
            bucket = by_sf[key]
            while bucket:
                cand = bucket.pop()
                ko_n = _norm(cand.raw_ko)
                if ko_n in seen_ko:
                    continue
                seen_ko.add(ko_n)
                selected.append(cand)
                progressed = True
                break
        if not progressed:
            break

    if len(selected) < n_shots:
        raise FewShotVerificationError(
            [f"Could only select {len(selected)} unique raw_ko shots (requested {n_shots})"]
        )

    pack = FewShotPack(
        pack_id=pack_id or f"fewshot_{mode}_{n_shots}_s{seed}",
        mode=mode,
        seed=seed,
        examples=tuple(
            FewShotExample(
                pair_id=p.pair_id,
                sub_factor=p.sub_factor.value,
                raw_ko=p.raw_ko,
                bad_en=p.bad_en,
                good_en=p.good_en,
            )
            for p in selected
        ),
    )
    assert_valid_fewshot_pack(pack)
    return pack


def render_fewshot_block(pack: FewShotPack) -> str:
    """Render a compact, readable few-shot style demonstration block."""
    assert_valid_fewshot_pack(pack)
    lines: list[str] = []
    if pack.mode == "direct":
        lines.append(
            f"Style Reference Examples ({len(pack.examples)} natural literary English translations — "
            "match this natural voice, idiom handling, and dialogue rhythm; do NOT re-translate these):"
        )
        for i, ex in enumerate(pack.examples, start=1):
            lines.append(f"Example {i} KO: {ex.raw_ko.strip()}")
            lines.append(f"Example {i} EN: {ex.good_en.strip()}")
    else:
        lines.append(
            f"Contrastive Style Examples ({len(pack.examples)} pairs — avoid stiff literal MTL and "
            "match the natural literary English style; do NOT re-translate these):"
        )
        for i, ex in enumerate(pack.examples, start=1):
            lines.append(f"Example {i} KO: {ex.raw_ko.strip()}")
            lines.append(f"Example {i} Stiff MTL (avoid): {ex.bad_en.strip()}")
            lines.append(f"Example {i} Natural EN (prefer): {ex.good_en.strip()}")
    return "\n".join(lines)


def build_fewshot_translation_messages(
    paragraphs: Sequence[str],
    fewshot_pack: FewShotPack,
    *,
    active_glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    rolling_tail: Sequence[str] = (),
    source_lang: str = "ko",
    genre: str = "fantasy_murim_xianxia",
) -> tuple[str, str]:
    """Build exact translate.py messages augmented with a verified few-shot demonstration block."""
    assert_valid_fewshot_pack(fewshot_pack)
    sys_prompt, usr_prompt = build_translation_messages(
        paragraphs,
        active_glossary=active_glossary,
        prev_summary=prev_summary,
        rolling_tail=rolling_tail,
        source_lang=source_lang,
        genre=genre,
    )
    demo_block = render_fewshot_block(fewshot_pack)
    augmented_user = f"{demo_block}\n\n---\n\n{usr_prompt}"
    return sys_prompt, augmented_user


class FewShotBackendAdapter:
    """Thin ChatBackend wrapper injecting a verified FewShotPack into every translation call.

    Preserves both ``complete`` and ``complete_batch`` so ``translate_document`` and batched
    ``rolling_tail=0`` OOD evaluators work seamlessly with zero code duplication.
    """

    def __init__(self, inner_backend: Any, fewshot_pack: FewShotPack) -> None:
        assert_valid_fewshot_pack(fewshot_pack)
        self._inner = inner_backend
        self.fewshot_pack = fewshot_pack
        self._demo_block = render_fewshot_block(fewshot_pack)

    def _augment(self, user_prompt: str) -> str:
        return f"{self._demo_block}\n\n---\n\n{user_prompt}"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self._inner.complete(system_prompt, self._augment(user_prompt))

    def complete_batch(self, prompts: Sequence[tuple[str, str]]) -> list[str]:
        aug = [(sys_p, self._augment(usr_p)) for sys_p, usr_p in prompts]
        if hasattr(self._inner, "complete_batch"):
            return self._inner.complete_batch(aug)
        return [self._inner.complete(s, u) for s, u in aug]
