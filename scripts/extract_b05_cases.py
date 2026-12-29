#!/usr/bin/env python3
"""Thin CLI driver extracting Phase B0.5 persistent semantic failures + matched controls (read-only)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from webnovel_tl.semantic_diag import (  # noqa: E402
    dump_semantic_cases_jsonl,
    extract_persistent_cases_from_b0,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract the persistent semantic failures + matched passed controls for Phase B0.5."
    )
    parser.add_argument(
        "--audit-dir",
        required=True,
        help="Path to audit_v1 directory containing suite.jsonl, effects.json, and stageB0_budget_sweep/.",
    )
    parser.add_argument(
        "--baseline-off-jsonl",
        default=None,
        help="Optional SVD a050 thinking-OFF translations JSONL for Test G/H self-verification.",
    )
    parser.add_argument("--num-controls", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", default=None)
    args = parser.parse_args(argv)

    audit_dir = Path(args.audit_dir)
    sweep_dir = audit_dir / "stageB0_budget_sweep"
    off_path = Path(args.baseline_off_jsonl) if args.baseline_off_jsonl else None
    if off_path is None:
        cand = audit_dir / "gemma_preflight" / "svd_a050_off.jsonl"
        if cand.is_file():
            off_path = cand

    cases = extract_persistent_cases_from_b0(
        suite_jsonl=audit_dir / "suite.jsonl",
        effects_json=audit_dir / "effects.json",
        key_r1_jsonl=sweep_dir / "key_r1_fwd.jsonl",
        key_r2_jsonl=sweep_dir / "key_r2_rev.jsonl",
        reviews_r1_jsonl=sweep_dir / "reviews_r1_fwd.jsonl",
        reviews_r2_jsonl=sweep_dir / "reviews_r2_rev.jsonl",
        baseline_off_jsonl=off_path,
        num_matched_controls=int(args.num_controls),
        seed=int(args.seed),
    )

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(dump_semantic_cases_jsonl(cases), encoding="utf-8")

    failures = [c for c in cases if c.is_persistent_failure]
    controls = [c for c in cases if not c.is_persistent_failure]
    curated_fail = [c for c in failures if c.has_mechanistic_probe_spec]
    curated_ctrl = [c for c in controls if c.has_mechanistic_probe_spec]
    verified_sent = [c for c in cases if c.target_sentence_verified]

    summary = {
        "type": "b05_persistent_cases_summary",
        "total_cases": len(cases),
        "persistent_semantic_failures": len(failures),
        "matched_passed_controls": len(controls),
        "verified_target_sentences": len(verified_sent),
        "curated_failure_specs": len(curated_fail),
        "curated_control_specs": len(curated_ctrl),
        "curated_failure_case_ids": [c.case_id for c in curated_fail],
        "curated_control_case_ids": [c.case_id for c in curated_ctrl],
        "failures_by_archetype": dict(Counter(c.archetype for c in failures).most_common()),
        "failures_by_family": dict(Counter(c.family for c in failures).most_common()),
        "failures_by_scene": dict(Counter(c.scene_id for c in failures).most_common()),
    }
    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[b05-extract] Wrote {len(cases)} verified cases ({len(failures)} persistent semantic failures + "
        f"{len(controls)} controls | curated mech specs: {len(curated_fail)} fail + {len(curated_ctrl)} ctrl | "
        f"verified evidence spans: {len(verified_sent)}) -> {out_jsonl}",
        flush=True,
    )
    print("  By archetype:", summary["failures_by_archetype"], flush=True)
    print("  By family:   ", summary["failures_by_family"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
