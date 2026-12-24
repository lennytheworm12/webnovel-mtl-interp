#!/usr/bin/env python3
"""Colab GPU runner for Experiment 5: does activation steering still help after fine-tuning?

Loads one 4-bit base model plus the fine-tuned LoRA adapter and runs a 2x2 design in a single
process, switching the adapter off for the untuned arms:

1. Fit CAA directions (overall + 3 sub-factors) at L11 and L26 on BOTH the untuned and the
   fine-tuned model, and record how far fine-tuning rotated each direction (cosine) and how far
   it already moved the residual stream along the untuned direction (projection shift).
2. Translate every suite under each arm in ``ARMS``. The pre-registered primary comparison is
   ``tuned_combo_refit`` vs ``tuned_base``; ``tuned_combo_rand`` is its matched-norm control.

Every (suite, arm) output is written as soon as it finishes. Re-running the same command resumes,
so work can be split into Colab-sized units with ``--max-minutes``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence

COLAB_REPO_DIR = Path("/content/webnovel-tl")

for _cand_dir in (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "scripts",
    COLAB_REPO_DIR / "scripts",
):
    if (_cand_dir / "colab_model_utils.py").is_file() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from run_circuits_colab import (  # noqa: E402
    _bootstrap_environment,
    _build_greedy_backend,
    _extract_layer_means,
)
from run_interp_colab import _load_model_and_tokenizer  # noqa: E402

Weights = Literal["untuned", "tuned"]
STEER_LAYERS: tuple[int, ...] = (11, 26)
OVERALL = "overall_caa"
DIALOGUE = "dialogue_honorific"
IDIOM = "idiom_calque"
SYNTAX = "syntax_rhythm"
RANDOM = "random"
PRIMARY_ARM = "tuned_combo_refit"
CONTROL_ARM = "tuned_combo_rand"

# suite -> (path relative to repo root or pack dir, rolling tail). Tails match the published evals.
BENCHMARK_SUITES: dict[str, tuple[str, int]] = {
    "stress": ("ko_webnovel_stress.jsonl", 3),
    "continuity": ("ko_long_context_continuity.jsonl", 3),
}
PACK_SUITES: dict[str, tuple[str, int]] = {
    "idiom": ("ood_idiom_holdout.jsonl", 0),
    "drama": ("ood_aihub_drama_test.jsonl", 0),
    "literary": ("ood_wmt24pp_literary.jsonl", 3),
}


@dataclass(frozen=True)
class Knob:
    """One steering term: ``alpha * mean_residual_norm * direction(label)`` at ``layer``."""

    layer: int
    label: str
    alpha: float


@dataclass(frozen=True)
class Arm:
    """A decoding arm: which weights run, which weights the directions were fitted on, and knobs."""

    tag: str
    weights: Weights
    fitted_on: Weights
    knobs: tuple[Knob, ...] = ()


_COMBO = (Knob(11, DIALOGUE, 0.10), Knob(26, IDIOM, 0.06))

# Ordered so the arms that answer the main question finish first.
ARMS: tuple[Arm, ...] = (
    Arm("tuned_base", "tuned", "tuned"),
    Arm(PRIMARY_ARM, "tuned", "tuned", _COMBO),
    Arm(CONTROL_ARM, "tuned", "tuned", (Knob(11, RANDOM, 0.10), Knob(26, RANDOM, 0.06))),
    Arm("untuned_base", "untuned", "untuned"),
    Arm("untuned_combo", "untuned", "untuned", _COMBO),
    Arm("tuned_combo_transfer", "tuned", "untuned", _COMBO),
    Arm("tuned_combo_half", "tuned", "tuned", (Knob(11, DIALOGUE, 0.05), Knob(26, IDIOM, 0.03))),
    Arm("tuned_L11_dialogue", "tuned", "tuned", (Knob(11, DIALOGUE, 0.12),)),
    Arm("tuned_L11_caa", "tuned", "tuned", (Knob(11, OVERALL, 0.12),)),
    Arm("tuned_L26_caa", "tuned", "tuned", (Knob(26, OVERALL, 0.06),)),
)


def select_named(raw: str | None, available: Sequence[str], *, what: str) -> tuple[str, ...]:
    """Parse a comma-separated subset of ``available`` (None = all), preserving declared order."""
    if raw is None:
        return tuple(available)
    wanted = {x.strip() for x in raw.split(",") if x.strip()}
    unknown = sorted(wanted - set(available))
    if unknown or not wanted:
        raise ValueError(f"Unknown or empty {what} {unknown}; choose from {list(available)}")
    return tuple(x for x in available if x in wanted)


def resolve_suite_paths(
    repo_root: Path, pack_dir: Path | None, suites: Sequence[str]
) -> dict[str, tuple[Path, int]]:
    """Map suite names to (path, rolling_tail), failing before any GPU work if one is missing."""
    out: dict[str, tuple[Path, int]] = {}
    for name in suites:
        if name in BENCHMARK_SUITES:
            fname, tail = BENCHMARK_SUITES[name]
            path = repo_root / "benchmarks" / fname
        else:
            fname, tail = PACK_SUITES[name]
            if pack_dir is None:
                raise ValueError(f"Suite {name!r} needs --pack-dir (webnovel-tl build_ood_eval_pack.py)")
            path = pack_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Suite {name!r} not found at {path}")
        out[name] = (path, tail)
    return out


def resolve_adapter_dir(raw: Path, extract_root: Path) -> Path:
    """Accept an adapter directory or the zip written by the training scripts."""
    root = raw
    if raw.is_file() and raw.suffix == ".zip":
        root = extract_root / raw.stem
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(raw) as zf:
            zf.extractall(root)
    hits = sorted(root.rglob("adapter_config.json")) if root.is_dir() else []
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one adapter_config.json under {raw}, found {len(hits)}")
    return hits[0].parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_or_write_run_config(path: Path, config: Mapping[str, Any]) -> None:
    """Refuse to resume into an output directory produced with different inputs."""
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in {*previous, *config} if previous.get(k) != config.get(k))
        if changed:
            raise ValueError(f"{path} was written with different {changed}; use a new --output-dir")
        return
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def verify_adapter_loaded(model: Any, adapter_dir: Path) -> int:
    """Confirm trained LoRA weights reached the model.

    PEFT only warns when adapter keys do not match the model, which would leave ``lora_B`` at its
    zero init and silently turn every "tuned" arm into the untuned model.
    """
    from safetensors import safe_open

    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as fh:
        saved = sum(
            1 for key in fh.keys() if ".lora_B." in key and bool(fh.get_tensor(key).any())
        )
    loaded = sum(
        1 for name, p in model.named_parameters() if ".lora_B." in name and bool(p.detach().any())
    )
    if saved == 0 or loaded != saved:
        raise RuntimeError(f"Adapter mismatch: {saved} trained lora_B tensors saved, {loaded} loaded")
    return loaded


@contextlib.contextmanager
def active_weights(model: Any, weights: Weights) -> Iterator[None]:
    """Run with the fine-tuned adapter enabled ("tuned") or bypassed ("untuned")."""
    if weights == "tuned":
        yield
    else:
        with model.disable_adapter():
            yield


def build_directives(
    arm: Arm, directions: Mapping[tuple[str, int, str], Any], *, random_seed: int
) -> list[Any]:
    """Turn an arm's knobs into steering directives; random knobs reuse the matched CAA scale."""
    from webnovel_tl import LayerSteeringDirective, random_unit_direction

    out: list[Any] = []
    for i, knob in enumerate(arm.knobs):
        if knob.label == RANDOM:
            ref = directions[(arm.fitted_on, knob.layer, OVERALL)]
            vec = random_unit_direction(ref.hidden_size, seed=random_seed + i)
            out.append(
                LayerSteeringDirective(knob.layer, vec, knob.alpha, scale=ref.mean_residual_norm)
            )
        else:
            art = directions[(arm.fitted_on, knob.layer, knob.label)]
            out.append(LayerSteeringDirective(knob.layer, art, knob.alpha))
    return out


def _mean_projection(vectors: Sequence[Sequence[float]], direction: Sequence[float]) -> float:
    return sum(sum(a * b for a, b in zip(v, direction)) for v in vectors) / len(vectors)


def fit_directions(
    model: Any, tokenizer: Any, args: argparse.Namespace, out_dir: Path
) -> dict[tuple[str, int, str], Any]:
    """Fit (or reload) directions for both weight settings and write the geometry comparison."""
    from webnovel_tl import (
        ContrastiveSplit,
        compute_cosine_matrix,
        dump_direction_json,
        fit_caa_direction,
        load_contrastive_jsonl,
        load_direction_json,
    )

    labels = (OVERALL, DIALOGUE, IDIOM, SYNTAX)
    dir_root = out_dir / "directions"
    geometry_path = out_dir / "direction_geometry.json"
    keys = [(w, l, lab) for w in ("untuned", "tuned") for l in STEER_LAYERS for lab in labels]
    paths = {k: dir_root / f"direction_{k[0]}_L{k[1]}_{k[2]}.json" for k in keys}
    if geometry_path.is_file():
        print("[fit] Reusing saved directions", flush=True)
        return {k: load_direction_json(p.read_text(encoding="utf-8")) for k, p in paths.items()}

    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]
    held = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]
    if not train or not held:
        raise ValueError("--pairs-jsonl must contain both probe_train and probe_eval pairs")

    dir_root.mkdir(parents=True, exist_ok=True)
    directions: dict[tuple[str, int, str], Any] = {}
    auroc: dict[str, Any] = {}
    held_means: dict[tuple[str, str], dict[int, list[list[float]]]] = {}
    for weights in ("untuned", "tuned"):
        t0 = time.perf_counter()
        with active_weights(model, weights):
            def _means(texts: list[str]) -> dict[int, list[list[float]]]:
                return _extract_layer_means(
                    model, tokenizer, texts, STEER_LAYERS, batch_size=args.batch_size
                )

            tr_good, tr_bad = _means([p.good_en for p in train]), _means([p.bad_en for p in train])
            ev_good, ev_bad = _means([p.good_en for p in held]), _means([p.bad_en for p in held])
        held_means[(weights, "good")], held_means[(weights, "bad")] = ev_good, ev_bad
        for layer in STEER_LAYERS:
            for label in labels:
                tr = [i for i, p in enumerate(train) if label in (OVERALL, p.sub_factor.value)]
                ev = [i for i, p in enumerate(held) if label in (OVERALL, p.sub_factor.value)]
                if len(tr) < 4 or not ev:
                    raise ValueError(f"Too few contrastive pairs for {label!r}: {len(tr)} / {len(ev)}")
                art, metrics = fit_caa_direction(
                    [tr_good[layer][i] for i in tr],
                    [tr_bad[layer][i] for i in tr],
                    model_id=args.model,
                    layer_index=layer,
                    label=label,
                    eval_good=[ev_good[layer][i] for i in ev],
                    eval_bad=[ev_bad[layer][i] for i in ev],
                    metadata={"weights": weights},
                )
                directions[(weights, layer, label)] = art
                auroc[f"{weights}:L{layer}:{label}"] = metrics.eval_auroc
                paths[(weights, layer, label)].write_text(dump_direction_json(art), encoding="utf-8")
        print(f"[fit] {weights} directions in {time.perf_counter() - t0:.1f}s", flush=True)

    cosine: dict[str, float] = {}
    shift: dict[str, float] = {}
    for layer in STEER_LAYERS:
        for label in labels:
            base = directions[("untuned", layer, label)]
            mat = compute_cosine_matrix(
                {"untuned": base.direction, "tuned": directions[("tuned", layer, label)].direction}
            )
            cosine[f"L{layer}:{label}"] = mat["untuned"]["tuned"]
            for side in ("good", "bad"):
                delta = _mean_projection(
                    held_means[("tuned", side)][layer], base.direction
                ) - _mean_projection(held_means[("untuned", side)][layer], base.direction)
                # Same units as alpha: +0.05 means fine-tuning alone moved it like alpha=+0.05.
                shift[f"L{layer}:{label}:{side}"] = round(delta / base.mean_residual_norm, 6)
    # Written last: its presence marks the direction files as complete.
    geometry_path.write_text(
        json.dumps(
            {
                "train_pairs": len(train),
                "eval_pairs": len(held),
                "cosine_untuned_vs_tuned": cosine,
                "tuning_shift_in_alpha_units": shift,
                "held_out_auroc": auroc,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[fit] cos(untuned, tuned) = {cosine}", flush=True)
    return directions


def _run(args: argparse.Namespace, repo_root: Path) -> int:
    from webnovel_tl import (
        MultiLayerSteeringContext,
        TranslateConfig,
        dump_jsonl,
        load_jsonl,
        translate_document,
    )

    started = time.perf_counter()
    all_suites = (*BENCHMARK_SUITES, *PACK_SUITES)
    suites = resolve_suite_paths(
        repo_root,
        Path(args.pack_dir) if args.pack_dir else None,
        select_named(args.suites, all_suites, what="suite"),
    )
    arm_tags = select_named(args.arms, [a.tag for a in ARMS], what="arm")
    arms = [a for a in ARMS if a.tag in arm_tags]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    # L4 runs in bf16 and T4 in fp16, so arms from different GPUs are not comparable.
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    adapter_dir = resolve_adapter_dir(Path(args.adapter), Path(args.adapter_extract_dir))
    base_id = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8")).get(
        "base_model_name_or_path"
    )
    if base_id and base_id != args.model:
        raise ValueError(f"Adapter was trained on {base_id!r}, not --model {args.model!r}")
    check_or_write_run_config(
        out_dir / "run_config.json",
        {
            "model": args.model,
            "revision": args.revision,
            "gpu": gpu,
            "adapter_sha256": _sha256(adapter_dir / "adapter_model.safetensors"),
            "pairs_sha256": _sha256(Path(args.pairs_jsonl)),
            "random_seed": args.random_seed,
            "max_chunk_paragraphs": args.max_chunk_paragraphs,
            "max_chunk_chars": args.max_chunk_chars,
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": args.repetition_penalty,
        },
    )

    todo = [
        (suite, arm)
        for arm in arms
        for suite in suites
        if not (out_dir / suite / f"{arm.tag}.jsonl").is_file()
    ]
    print(f"[plan] {len(todo)} of {len(arms) * len(suites)} translations left", flush=True)
    if not todo:
        return 0

    args.adapter = str(adapter_dir)
    model, tokenizer, compute_dtype, pad_id = _load_model_and_tokenizer(args)
    print(f"[adapter] {verify_adapter_loaded(model, adapter_dir)} trained LoRA modules active", flush=True)
    directions = fit_directions(model, tokenizer, args, out_dir)
    backend = _build_greedy_backend(model, tokenizer, pad_id, args)

    for done, (suite, arm) in enumerate(todo):
        elapsed_min = (time.perf_counter() - started) / 60.0
        if args.max_minutes is not None and elapsed_min >= args.max_minutes:
            print(f"[paused] {len(todo) - done} left after {elapsed_min:.0f} min; re-run to resume", flush=True)
            return 0
        path, tail = suites[suite]
        doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
        cfg = TranslateConfig(
            max_chunk_chars=args.max_chunk_chars,
            max_chunk_paragraphs=args.max_chunk_paragraphs,
            rolling_tail_paragraphs=tail,
            source_lang=doc.source_lang,
            genre=doc.genre,
        )
        directives = build_directives(arm, directions, random_seed=args.random_seed)
        t0 = time.perf_counter()
        with active_weights(model, arm.weights), MultiLayerSteeringContext(model, directives):
            scored, res = translate_document(doc, backend, config=cfg)
        dt = time.perf_counter() - t0

        out_path = out_dir / suite / f"{arm.tag}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp")
        tmp_path.write_text(dump_jsonl(scored), encoding="utf-8")
        tmp_path.replace(out_path)
        row = {
            "suite": suite,
            "arm": arm.tag,
            "elapsed_s": round(dt, 1),
            "warnings": len(res.warnings),
            "gpu": gpu,
            "dtype": str(compute_dtype),
        }
        with (out_dir / "telemetry.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[steer] {done + 1}/{len(todo)} {suite:10s} {arm.tag:22s} {dt:6.1f}s warn={len(res.warnings)}", flush=True)
    print(f"[done] Experiment 5 translations complete -> {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 5: steering on the fine-tuned model.")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--adapter", required=True, help="Adapter directory or zip")
    parser.add_argument("--adapter-extract-dir", default="/tmp/exp5_adapter")
    parser.add_argument("--pairs-jsonl", required=True)
    parser.add_argument("--pack-dir", default=None, help="ood_v1 pack from webnovel-tl")
    parser.add_argument("--suites", default=None, help="Comma-separated subset (default: all five)")
    parser.add_argument("--arms", default=None, help="Comma-separated subset (default: all)")
    parser.add_argument("--max-minutes", type=float, default=None, help="Stop starting new work after this")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-chunk-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-chars", type=int, default=1200)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    return _run(args, _bootstrap_environment())


if __name__ == "__main__":
    raise SystemExit(main())
