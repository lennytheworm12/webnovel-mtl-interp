"""Hermetic unit tests for zero-leakage 20-shot contrastive prompting baseline."""

from __future__ import annotations

import pytest

from webnovel_tl.contrastive import ContrastivePair, ContrastiveSplit, SubFactor
from webnovel_tl.fewshot import (
    FewShotBackendAdapter,
    FewShotVerificationError,
    build_fewshot_translation_messages,
    dump_fewshot_pack_json,
    load_fewshot_pack_json,
    render_fewshot_block,
    select_balanced_fewshot_pack,
)


def _make_pairs(per_sf: int = 8) -> list[ContrastivePair]:
    pairs: list[ContrastivePair] = []
    idx = 0
    for sf in SubFactor:
        for j in range(per_sf):
            split = ContrastiveSplit.PROBE_TRAIN if j < per_sf - 2 else ContrastiveSplit.PROBE_EVAL
            pairs.append(
                ContrastivePair(
                    pair_id=f"p_{sf.value}_{j}",
                    split=split,
                    sub_factor=sf,
                    source="synthetic_test",
                    raw_ko=f"한국어 문장 {sf.value} 번호 {j}.",
                    bad_en=f"Stiff literal English {sf.value} number {j}.",
                    good_en=f"Natural literary English {sf.value} number {j}.",
                )
            )
            idx += 1
    return pairs


def test_select_balanced_20shot_pack_stratified_and_zero_leakage() -> None:
    pairs = _make_pairs(per_sf=8)  # 6 train + 2 eval per sub-factor = 24 train, 8 eval
    eval_raws = [p.raw_ko for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]
    extra_excluded = pairs[0].raw_ko

    pack = select_balanced_fewshot_pack(
        pairs,
        n_shots=20,
        mode="direct",
        seed=42,
        exclude_raw_texts=[*eval_raws, extra_excluded],
    )
    assert len(pack.examples) == 20
    # Must never include any PROBE_EVAL or explicitly excluded Korean strings
    selected_ko = {ex.raw_ko for ex in pack.examples}
    assert selected_ko.isdisjoint(set(eval_raws))
    assert extra_excluded not in selected_ko
    # Stratified evenly across all 4 sub-factors (5 each!)
    counts: dict[str, int] = {}
    for ex in pack.examples:
        counts[ex.sub_factor] = counts.get(ex.sub_factor, 0) + 1
    assert counts == {sf.value: 5 for sf in SubFactor}

    # JSON roundtrip preserves exact pack
    reloaded = load_fewshot_pack_json(dump_fewshot_pack_json(pack))
    assert reloaded == pack


def test_direct_vs_contrastive_prompt_rendering_and_adapter() -> None:
    pairs = _make_pairs(per_sf=6)
    p_dir = select_balanced_fewshot_pack(pairs, n_shots=4, mode="direct", seed=1)
    p_con = select_balanced_fewshot_pack(pairs, n_shots=4, mode="contrastive", seed=1)

    blk_dir = render_fewshot_block(p_dir)
    blk_con = render_fewshot_block(p_con)
    assert "Stiff MTL (avoid):" not in blk_dir
    assert "Stiff MTL (avoid):" in blk_con
    assert "Natural EN (prefer):" in blk_con

    sys_p, usr_p = build_fewshot_translation_messages(["검기가 번쩍였다."], p_con)
    assert "Source Paragraphs:\n[1] 검기가 번쩍였다." in usr_p
    assert "Contrastive Style Examples (4 pairs" in usr_p
    assert sys_p.strip()

    class _RecorderBackend:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def complete(self, sys_prompt: str, user_prompt: str) -> str:
            self.calls.append((sys_prompt, user_prompt))
            return "[1] Sword qi flashed."

        def complete_batch(self, prompts):
            self.calls.extend(prompts)
            return ["[1] Sword qi flashed." for _ in prompts]

    rec = _RecorderBackend()
    wrapped = FewShotBackendAdapter(rec, p_dir)
    assert wrapped.complete("SYS", "Source Paragraphs:\n[1] 테스트") == "[1] Sword qi flashed."
    assert len(rec.calls) == 1
    assert "Style Reference Examples (4 natural" in rec.calls[0][1]

    out_batch = wrapped.complete_batch([("SYS", "[1] A"), ("SYS", "[1] B")])
    assert len(out_batch) == 2
    assert len(rec.calls) == 3


def test_select_fewshot_raises_when_insufficient_eligible_pairs() -> None:
    pairs = _make_pairs(per_sf=3)  # only 1 train per sf = 4 total
    with pytest.raises(FewShotVerificationError):
        select_balanced_fewshot_pack(pairs, n_shots=20)
