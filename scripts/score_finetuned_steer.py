#!/usr/bin/env python3
"""Score Experiment 5 (steering on the fine-tuned model) with gemini-decision-2.

Rubric scores use the published 12-segment chunks so they compare with earlier tables. Pairwise
win rates use smaller chunks (default 4 segments), because 12-segment chunks leave only 2 judged
units on Stress and 4 on Continuity, too few for a meaningful interval. The pooled interval
resamples chunks within each suite and weights the suites equally.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_finetuned_steer_colab import (  # noqa: E402
    ARMS,
    BENCHMARK_SUITES,
    PACK_SUITES,
    PRIMARY_ARM,
    resolve_suite_paths,
    select_named,
)
from run_gemini_bench import load_api_key  # noqa: E402
from webnovel_tl import ComparisonDocument, evaluate_static_readability, load_jsonl  # noqa: E402
from webnovel_tl.judge import (  # noqa: E402
    DEFAULT_DECISION_MODEL,
    DecisionBackend,
    GeminiDecisionBackend,
    evaluate_pairwise_against_anchor,
    evaluate_track_rubric,
)

# (candidate, anchor): every steered arm against its own unsteered weights, plus tuning alone.
COMPARISONS: tuple[tuple[str, str], ...] = (
    *((a.tag, f"{a.weights}_base") for a in ARMS if a.knobs),
    ("tuned_base", "untuned_base"),
)


def pooled_win_rate(
    chunk_wins_by_suite: Mapping[str, Sequence[float]],
    *,
    n_resamples: int = 5000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Suite-balanced mean win rate with a 95% interval from a within-suite chunk bootstrap."""
    groups = [list(v) for v in chunk_wins_by_suite.values()]
    if not groups or any(not g for g in groups):
        raise ValueError("Every suite needs at least one judged chunk")

    def _mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs)

    rng = random.Random(seed)
    draws = sorted(
        _mean([_mean(rng.choices(g, k=len(g))) for g in groups]) for _ in range(n_resamples)
    )
    lo, hi = draws[int(0.025 * (n_resamples - 1))], draws[int(0.975 * (n_resamples - 1))]
    return round(_mean([_mean(g) for g in groups]), 2), round(lo, 2), round(hi, 2)


def load_arm(ref: ComparisonDocument, path: Path) -> ComparisonDocument:
    """Attach an arm's translations to the reference document, requiring full coverage."""
    got = {s.index: (s.candidate or "") for s in load_jsonl(path.read_text(encoding="utf-8-sig")).segments}
    missing = [s.index for s in ref.segments if s.index not in got]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} segment(s): {missing[:5]}")
    return replace(ref, segments=tuple(replace(s, candidate=got[s.index]) for s in ref.segments))


def score_run(
    run_dir: Path,
    suites: Mapping[str, tuple[Path, int]],
    backend: DecisionBackend,
    *,
    pairwise_chunk_size: int = 4,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Score every arm that is present for all requested suites."""
    present = [
        a.tag for a in ARMS if all((run_dir / s / f"{a.tag}.jsonl").is_file() for s in suites)
    ]
    comparisons = [(c, a) for c, a in COMPARISONS if c in present and a in present]
    if not comparisons:
        raise ValueError(f"No comparable arms cover all of {list(suites)} in {run_dir}")

    rubric: dict[str, dict[str, Any]] = {tag: {} for tag in present}
    static: dict[str, dict[str, Any]] = {tag: {} for tag in present}
    wins: dict[tuple[str, str], dict[str, tuple[float, ...]]] = {c: {} for c in comparisons}
    for suite, (path, tail) in suites.items():
        ref = load_jsonl(path.read_text(encoding="utf-8-sig"))
        mode = "continuity" if suite == "continuity" else "standard"
        docs = {tag: load_arm(ref, run_dir / suite / f"{tag}.jsonl") for tag in present}
        texts = {tag: [s.candidate or "" for s in d.segments] for tag, d in docs.items()}
        common: dict[str, Any] = {
            "max_workers": max_workers, "rubric_mode": mode, "context_tail_paragraphs": tail,
        }
        for tag, doc in docs.items():
            print(f"[judge] {suite} / {tag}", flush=True)
            rubric[tag][suite] = evaluate_track_rubric(
                doc, "candidate", backend, track_label=tag, **common
            ).to_dict()
            static[tag][suite] = evaluate_static_readability(doc, track="candidate").to_dict()
        for cand, anchor in comparisons:
            wins[(cand, anchor)][suite] = evaluate_pairwise_against_anchor(
                [s.raw for s in ref.segments],
                texts[cand],
                texts[anchor],
                backend,
                glossary=ref.glossary,
                prev_summary=ref.prev_summary,
                candidate_label=cand,
                anchor_label=anchor,
                chunk_size=pairwise_chunk_size,
                **common,
            ).chunk_win_rates

    pairwise = []
    for (cand, anchor), by_suite in wins.items():
        rate, lo, hi = pooled_win_rate(by_suite)
        pairwise.append({
            "candidate": cand,
            "anchor": anchor,
            "primary": cand == PRIMARY_ARM,
            "pooled_win_rate": rate,
            "ci_low": lo,
            "ci_high": hi,
            "judged_chunks": sum(len(v) for v in by_suite.values()),
            "suite_win_rates": {s: round(sum(v) / len(v), 2) for s, v in by_suite.items()},
            "chunk_win_rates": {s: list(v) for s, v in by_suite.items()},
        })
    return {
        "suites": list(suites),
        "arms": present,
        "pairwise_chunk_size": pairwise_chunk_size,
        "pairwise": pairwise,
        "rubric": rubric,
        "static": static,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    suites = report["suites"]
    lines = [
        "# Experiment 5: steering on the fine-tuned model",
        "",
        "## Judge score (0-100)",
        "",
        "| Arm | " + " | ".join(suites) + " | Average |",
        "| --- |" + " ---: |" * (len(suites) + 1),
    ]
    for tag in report["arms"]:
        scores = [report["rubric"][tag][s]["judge_score"] for s in suites]
        cells = " | ".join(f"{x:.2f}" for x in (*scores, sum(scores) / len(scores)))
        lines.append(f"| `{tag}` | {cells} |")
    lines += [
        "",
        "## Pairwise win rate",
        "",
        f"Judged in {report['pairwise_chunk_size']}-segment chunks, both orders. "
        "Suites are weighted equally. Only the primary comparison is confirmatory; "
        "the other intervals are not corrected for multiple comparisons.",
        "",
        "| Comparison | " + " | ".join(suites) + " | Pooled [95% CI] | Chunks |",
        "| --- |" + " ---: |" * (len(suites) + 2),
    ]
    for row in report["pairwise"]:
        name = f"`{row['candidate']}` vs `{row['anchor']}`" + (" **(primary)**" if row["primary"] else "")
        cells = " | ".join(f"{row['suite_win_rates'][s]:.1f}" for s in suites)
        lines.append(
            f"| {name} | {cells} | {row['pooled_win_rate']:.1f} "
            f"[{row['ci_low']:.1f}, {row['ci_high']:.1f}] | {row['judged_chunks']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Experiment 5 outputs.")
    parser.add_argument("--run-dir", required=True, help="--output-dir of run_finetuned_steer_colab.py")
    parser.add_argument("--pack-dir", default=None)
    parser.add_argument("--suites", default=None, help="Comma-separated subset (default: all five)")
    parser.add_argument("--pairwise-chunk-size", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    from google import genai

    names = select_named(args.suites, (*BENCHMARK_SUITES, *PACK_SUITES), what="suite")
    suites = resolve_suite_paths(_REPO_ROOT, Path(args.pack_dir) if args.pack_dir else None, names)
    client = genai.Client(
        api_key=load_api_key(Path(args.env_file)), http_options={"api_version": "v1beta"}
    )
    backend = GeminiDecisionBackend(client, model=args.judge_model)
    report = score_run(
        Path(args.run_dir),
        suites,
        backend,
        pairwise_chunk_size=args.pairwise_chunk_size,
        max_workers=args.max_workers,
    )
    report["judge"] = {
        "model": args.judge_model,
        "requests": backend.request_count,
        "input_tokens": backend.total_input_tokens,
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_finetuned_steer.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    (out_dir / "eval_finetuned_steer.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
