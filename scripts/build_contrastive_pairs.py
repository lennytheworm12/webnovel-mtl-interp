#!/usr/bin/env python3
"""Build a verified, zero-leakage matched contrastive dataset for Part 2 probing.

Combines:
1. Curated original webnovel (raw, mtl, human) pairs from ``benchmarks/ko_webnovel_train_seed.jsonl``
2. Fact-matched stiff-MTL counterparts generated for clean zero-leakage Korean -> natural EN
   seeds drawn from ``benchmarks/ko_webnovel_train_seed_v2.jsonl`` and
   ``data/v9_general/v9_general_sft_stage1.jsonl`` across all 4 SubFactors:
   ``idiom_calque``, ``dialogue_honorific``, ``syntax_rhythm``, and ``general_mtl``.

Strictly verifies zero leakage against ``ko_webnovel_stress_v1``,
``ko_long_context_continuity_v1``, all 4 ``ood_v1`` domains, and any optional local
JSONL files present under ``data/``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from webnovel_tl.contrastive import (  # noqa: E402
    ContrastivePair,
    ContrastiveSplit,
    MatchedGoodSeed,
    SubFactor,
    assert_no_contrastive_eval_leakage,
    assert_valid_contrastive_dataset,
    build_bad_counterpart_messages,
    classify_error_tags_to_subfactor,
    dump_contrastive_jsonl,
    extract_curated_pairs_from_document,
    extract_good_seeds_from_sft_jsonl,
    load_contrastive_jsonl,
    stratified_train_eval_split,
    verify_contrastive_pair,
)
from webnovel_tl.ir import ComparisonDocument, load_jsonl  # noqa: E402
from webnovel_tl.translate import ChatBackend, parse_numbered_translation  # noqa: E402

DEFAULT_SOURCE_SUBFACTOR_MAP: dict[str, SubFactor] = {
    "v9_general_pi_idiom_prose": SubFactor.IDIOM_CALQUE,
    "v9_general_pi_aihub_drama": SubFactor.DIALOGUE_HONORIFIC,
    "v9_general_pi_multisession_dialogue": SubFactor.DIALOGUE_HONORIFIC,
    "v9_general_pi_ko_1930_novel": SubFactor.SYNTAX_RHYTHM,
    "v9_general_pi_bryan_fiction": SubFactor.GENERAL_MTL,
    "v9_general_agy_ko_1930_novel": SubFactor.GENERAL_MTL,
}


def load_eval_guard_docs(repo_root: Path) -> list[ComparisonDocument]:
    """Load all public benchmarks, OOD packs, and any local JSONL comparison docs for leakage guarding."""
    guard_paths: list[Path] = [
        repo_root / "benchmarks" / "ko_webnovel_stress.jsonl",
        repo_root / "benchmarks" / "ko_long_context_continuity.jsonl",
    ]
    ood_dir = repo_root / "data" / "eval_packs" / "ood_v1"
    if ood_dir.is_dir():
        for p in sorted(ood_dir.glob("*.jsonl")):
            guard_paths.append(p)
    local_data_dir = repo_root / "data"
    if local_data_dir.is_dir():
        for p in sorted(local_data_dir.glob("*.jsonl")):
            guard_paths.append(p)

    docs: list[ComparisonDocument] = []
    seen: set[str] = set()
    for p in guard_paths:
        if not p.is_file():
            continue
        doc = load_jsonl(p.read_text(encoding="utf-8-sig"))
        if doc.case_id not in seen:
            seen.add(doc.case_id)
            docs.append(doc)
    return docs


def _filter_leaking_seeds(
    seeds: Sequence[MatchedGoodSeed],
    guard_docs: Sequence[ComparisonDocument],
    *,
    min_substring_chars: int = 20,
) -> list[MatchedGoodSeed]:
    """Drop any candidate seed overlapping held-out eval benchmarks before API synthesis."""
    ws = re.compile(r"\s+")
    eval_norms: list[str] = []
    for doc in guard_docs:
        for seg in doc.segments:
            norm = ws.sub(" ", seg.raw).strip()
            if norm:
                eval_norms.append(norm)
    eval_exact = set(eval_norms)

    clean: list[MatchedGoodSeed] = []
    for seed in seeds:
        if "```" in seed.good_en or "---" in seed.good_en:
            continue
        norm_ko = ws.sub(" ", seed.raw_ko).strip()
        if norm_ko in eval_exact:
            continue
        if len(norm_ko) >= min_substring_chars and any(
            len(ev) >= min_substring_chars and (norm_ko in ev or ev in norm_ko)
            for ev in eval_norms
        ):
            continue
        clean.append(seed)
    return clean


def synthesize_matched_pairs(
    seeds: Sequence[MatchedGoodSeed],
    backend: ChatBackend,
    *,
    sub_factor: SubFactor,
    batch_size: int = 10,
    max_workers: int = 4,
) -> list[ContrastivePair]:
    """Generate fact-matched stiff-MTL counterparts in bounded parallel batches via ChatBackend."""
    if not (1 <= batch_size <= 25):
        raise ValueError(f"batch_size must be in [1, 25], got {batch_size}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    seed_list = list(seeds)
    batches = [
        (start, seed_list[start : start + batch_size])
        for start in range(0, len(seed_list), batch_size)
    ]

    def _run_batch(item: tuple[int, list[MatchedGoodSeed]]) -> list[ContrastivePair]:
        start, batch = item
        sys_p, user_p = build_bad_counterpart_messages(batch, sub_factor=sub_factor)
        raw_out = backend.complete(sys_p, user_p)
        parsed, warnings = parse_numbered_translation(raw_out, len(batch))
        if warnings:
            print(
                f"  [warn] {sub_factor.value} batch {start}..{start + len(batch)}: {warnings[0]}",
                flush=True,
            )
        out: list[ContrastivePair] = []
        for seed, bad_text in zip(batch, parsed):
            cand = ContrastivePair(
                pair_id=f"{sub_factor.value}:{seed.seed_id}",
                split=ContrastiveSplit.PROBE_TRAIN,
                sub_factor=sub_factor,
                source=seed.source,
                raw_ko=seed.raw_ko,
                bad_en=bad_text.strip(),
                good_en=seed.good_en,
                notes=f"fact_matched_counterpart:{sub_factor.value}",
            )
            if not verify_contrastive_pair(cand):
                out.append(cand)
        return out

    kept: list[ContrastivePair] = []
    if max_workers == 1 or len(batches) <= 1:
        for b in batches:
            kept.extend(_run_batch(b))
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as pool:
            for batch_out in pool.map(_run_batch, batches):
                kept.extend(batch_out)
    return kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build verified zero-leakage matched contrastive pairs for Part 2."
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(_REPO_ROOT / "data" / "interp" / "contrastive_pairs.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(_REPO_ROOT / "data" / "interp" / "contrastive_pairs_summary.json"),
    )
    parser.add_argument(
        "--sft-jsonl",
        default=str(_REPO_ROOT / "data" / "v9_general" / "v9_general_sft_stage1.jsonl"),
    )
    parser.add_argument("--seed-only", action="store_true", help="Only emit curated seed_v1 pairs (0 API).")
    parser.add_argument("--per-subfactor", type=int, default=80, help="Target count per focused sub-factor.")
    parser.add_argument("--general-target", type=int, default=160, help="Target count for general_mtl.")
    parser.add_argument("--eval-ratio", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--model", default="gemini-4-helium")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    guard_docs = load_eval_guard_docs(_REPO_ROOT)
    print(f"[guard] Loaded {len(guard_docs)} eval benchmark doc(s) for zero-leakage check.", flush=True)

    # 1. Start with curated original webnovel pairs from ko_webnovel_train_seed.jsonl.
    seed_v1_doc = load_jsonl(
        (_REPO_ROOT / "benchmarks" / "ko_webnovel_train_seed.jsonl").read_text(encoding="utf-8-sig")
    )
    all_pairs: list[ContrastivePair] = extract_curated_pairs_from_document(
        seed_v1_doc, source_label="ko_webnovel_train_seed_v1"
    )
    print(f"[seed_v1] Loaded {len(all_pairs)} curated (mtl, human) pairs.", flush=True)

    if not args.seed_only:
        from google import genai
        from run_gemini_bench import _GeminiInteractionsBackend, load_api_key

        api_key = load_api_key(Path(args.env_file))
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        backend = _GeminiInteractionsBackend(
            client,
            args.model,
            max_output_tokens=4096,
            thinking_level=args.thinking_level,
        )

        # Gather seed_v2 human webnovel pairs (need stiff-MTL counterparts) + v9 SFT seeds.
        seed_v2_doc = load_jsonl(
            (_REPO_ROOT / "benchmarks" / "ko_webnovel_train_seed_v2.jsonl").read_text(
                encoding="utf-8-sig"
            )
        )
        candidate_seeds: dict[SubFactor, list[MatchedGoodSeed]] = {sf: [] for sf in SubFactor}
        for seg in seed_v2_doc.segments:
            if not seg.human:
                continue
            sf = classify_error_tags_to_subfactor(seg.error_tags)
            candidate_seeds[sf].append(
                MatchedGoodSeed(
                    seed_id=f"seed_v2_{seg.index:04d}",
                    source="ko_webnovel_train_seed_v2",
                    sub_factor=sf,
                    raw_ko=seg.raw.strip(),
                    good_en=seg.human.strip(),
                )
            )

        sft_path = Path(args.sft_jsonl)
        if sft_path.is_file():
            sft_seeds = extract_good_seeds_from_sft_jsonl(
                sft_path.read_text(encoding="utf-8-sig"),
                source_to_subfactor=DEFAULT_SOURCE_SUBFACTOR_MAP,
            )
            for item in sft_seeds:
                candidate_seeds[item.sub_factor].append(item)

        rng = random.Random(args.seed)
        existing_counts = Counter(p.sub_factor for p in all_pairs)
        targets = {
            SubFactor.IDIOM_CALQUE: args.per_subfactor,
            SubFactor.DIALOGUE_HONORIFIC: args.per_subfactor,
            SubFactor.SYNTAX_RHYTHM: args.per_subfactor,
            SubFactor.GENERAL_MTL: args.general_target,
        }

        for sf in SubFactor:
            needed = max(0, targets[sf] - existing_counts[sf])
            if needed == 0:
                continue
            pool = _filter_leaking_seeds(candidate_seeds[sf], guard_docs)
            rng.shuffle(pool)
            # Oversample slightly (~20%) to absorb any length-ratio filter drops cleanly.
            take = pool[: int(needed * 1.20) + 6]
            print(
                f"[synth] {sf.value}: have={existing_counts[sf]}, target={targets[sf]}, "
                f"synthesizing from {len(take)} clean seeds (pool={len(pool)})...",
                flush=True,
            )
            synth = synthesize_matched_pairs(
                take,
                backend,
                sub_factor=sf,
                batch_size=args.batch_size,
                max_workers=4,
            )
            all_pairs.extend(synth[:needed])

        print(
            f"[api] model={args.model} requests={backend.request_count} "
            f"in_tok={backend.input_tokens:,} out_tok={backend.output_tokens:,} "
            f"thought_tok={backend.thought_tokens:,}",
            flush=True,
        )

    final_pairs = stratified_train_eval_split(
        all_pairs,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )
    assert_valid_contrastive_dataset(final_pairs)
    assert_no_contrastive_eval_leakage(final_pairs, guard_docs)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_contrastive_jsonl(final_pairs), encoding="utf-8")

    # Reload round-trip verification.
    reloaded = load_contrastive_jsonl(out_path.read_text(encoding="utf-8"))
    assert len(reloaded) == len(final_pairs)

    summary: dict[str, Any] = {
        "total_pairs": len(final_pairs),
        "by_split": dict(Counter(p.split.value for p in final_pairs)),
        "by_sub_factor": dict(Counter(p.sub_factor.value for p in final_pairs)),
        "by_split_and_factor": {
            f"{sp.value}:{sf.value}": sum(
                1 for p in final_pairs if p.split == sp and p.sub_factor == sf
            )
            for sp in ContrastiveSplit
            for sf in SubFactor
        },
        "by_source": dict(Counter(p.source for p in final_pairs)),
        "guard_docs": [d.case_id for d in guard_docs],
        "eval_leakage_count": 0,
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {len(final_pairs)} verified pairs to {out_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
