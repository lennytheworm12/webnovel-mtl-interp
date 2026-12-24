#!/usr/bin/env python3
"""Colab GPU runner for Experiment 3: Native Gated-MLP Neuron-Poles vs. Top-K SAE vs. Dense CAA.

Directly tests the Goodfire ("Neurons as an Interpretable Basis", 2026) vs. Leo Gao (SAE /
superposition) debate on Korean->English webnovel translationese:

1. ``discover``: Hooks ``mlp.down_proj`` input on target layers (e.g. L11, L26) across matched
   contrastive pairs, splits signed neurons into +pole / -pole, ranks by Cohen's d, collects
   backward+forward next-token snippets, computes exact output Logit Lens & CAA alignment,
   evaluates top-K sparse AUROC (full vs. p95/p99 tail + OOD Stress), and measures Goodfire-style
   KL-divergence extreme causal sparsity on held-out eval pairs.
2. ``causal-sweep``: Runs surgical generation-time neuron-pole interventions (p99 tail-zero,
   p95 tail-zero, full pole-zero, top-32/128 dual-pole steering, and matched random-pole controls)
   on Stress & Continuity benchmarks, logging exact spike counts for every arm.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

COLAB_REPO_DIR = Path("/content/webnovel-tl")
COLAB_BUNDLE_ZIP = Path("/content/webnovel_tl_bundle.zip")

for _cand_dir in (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "scripts",
    COLAB_REPO_DIR / "scripts",
):
    if (_cand_dir / "colab_model_utils.py").is_file() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from colab_model_utils import (  # noqa: E402
    _format_eos_token_ids,
    _load_4bit_model,
    _needs_transformers_install,
    _normalize_token_ids,
    _resolve_hf_token,
    _resolve_pad_token_id,
    _should_add_special_tokens,
)


def _bootstrap_environment() -> Path:
    local_root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    if (local_root / "src" / "webnovel_tl").is_dir():
        repo_root = local_root
    elif COLAB_BUNDLE_ZIP.is_file():
        repo_root = COLAB_REPO_DIR
        repo_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(COLAB_BUNDLE_ZIP, "r") as zf:
            zf.extractall(repo_root)
    else:
        raise RuntimeError("Repo source and /content/webnovel_tl_bundle.zip not found")

    for sub in (repo_root / "src", repo_root / "scripts"):
        if str(sub) not in sys.path:
            sys.path.insert(0, str(sub))

    try:
        import webnovel_tl  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root)])

    installed_tf: str | None
    try:
        installed_tf = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        installed_tf = None
    need_ml_install = _needs_transformers_install(installed_tf)
    for pkg in ("peft", "bitsandbytes", "accelerate", "scikit-learn"):
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            need_ml_install = True
    if need_ml_install:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=5.5.0",
                "peft",
                "bitsandbytes",
                "accelerate",
                "scikit-learn",
            ]
        )
    return repo_root


def _sanitize_slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower() or "model"


def _load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any, Any, Any]:
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = _normalize_token_ids(tokenizer.eos_token_id)[0]
    model = _load_4bit_model(
        args.model,
        quantization_config=bnb_config,
        compute_dtype=compute_dtype,
        revision=args.revision,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, tokenizer, compute_dtype, _resolve_pad_token_id(tokenizer, model)


def _build_greedy_backend(model: Any, tokenizer: Any, pad_id: int, args: argparse.Namespace) -> Any:
    import torch

    eos_ids = _normalize_token_ids(
        tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)
    )
    eos_stop = _format_eos_token_ids(eos_ids)

    class _GreedyBackend:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=_should_add_special_tokens(prompt_text, tokenizer.bos_token),
            ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "repetition_penalty": args.repetition_penalty,
                "pad_token_id": pad_id,
                "do_sample": False,
            }
            if eos_stop is not None:
                gen_kwargs["eos_token_id"] = eos_stop
            with torch.no_grad():
                out_ids = model.generate(**inputs, **gen_kwargs)
            return tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True)

    return _GreedyBackend()


def _parse_dir_map(items: Sequence[str]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected LAYER=PATH, got {item!r}")
        l_str, p_str = item.split("=", 1)
        out[int(l_str.strip())] = Path(p_str.strip())
    return out


def _run_all(args: argparse.Namespace) -> int:
    from webnovel_tl import (
        ContrastiveSplit,
        NeuronPoleInterventionContext,
        NeuronPoleSpec,
        TranslateConfig,
        discover_mlp_neuron_poles,
        dump_jsonl,
        dump_neuron_pole_catalog_json,
        load_contrastive_jsonl,
        load_direction_json,
        load_jsonl,
        measure_tail_kl_sparsity,
        select_random_pole_specs,
        translate_document,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    caa_map = _parse_dir_map(args.caa_direction)

    # Load matched contrastive pairs
    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]
    eval_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]

    train_bad = [p.bad_en for p in train_pairs]
    train_good = [p.good_en for p in train_pairs]
    train_bad_ids = [f"{p.sub_factor.value}:{p.pair_id}:bad" for p in train_pairs]
    train_good_ids = [f"{p.sub_factor.value}:{p.pair_id}:good" for p in train_pairs]
    eval_bad = [p.bad_en for p in eval_pairs]
    eval_good = [p.good_en for p in eval_pairs]

    stress_doc = load_jsonl(Path(args.stress_jsonl).read_text(encoding="utf-8-sig"))
    cont_doc = (
        load_jsonl(Path(args.continuity_jsonl).read_text(encoding="utf-8-sig"))
        if args.continuity_jsonl
        else None
    )
    ood_bad = [s.mtl for s in stress_doc.segments if s.mtl]
    ood_good = [s.human for s in stress_doc.segments if s.human]

    model, tokenizer, _, pad_id = _load_model_and_tokenizer(args)

    # ---- Stage 1: Native Gated-MLP Neuron-Pole Discovery + KL Extreme-Sparsity ----
    catalogs: dict[int, Any] = {}
    kl_reports: dict[int, Any] = {}
    for layer_idx in layers:
        t0 = time.perf_counter()
        caa_vec = None
        if layer_idx in caa_map and caa_map[layer_idx].is_file():
            caa_vec = load_direction_json(caa_map[layer_idx].read_text(encoding="utf-8")).direction
        print(f"[discover] Layer {layer_idx} (train={len(train_pairs)}, eval={len(eval_pairs)})...", flush=True)
        cat = discover_mlp_neuron_poles(
            model,
            tokenizer,
            model_id=args.model,
            layer_index=layer_idx,
            train_bad_texts=train_bad,
            train_good_texts=train_good,
            eval_bad_texts=eval_bad,
            eval_good_texts=eval_good,
            ood_bad_texts=ood_bad,
            ood_good_texts=ood_good,
            caa_direction=caa_vec,
            doc_ids_bad=train_bad_ids,
            doc_ids_good=train_good_ids,
            top_n_per_polarity=args.top_n_per_polarity,
            top_examples=6,
            sparse_k_grid=(4, 8, 16, 32, 64, 128),
            batch_size=args.batch_size,
            max_length=384,
            compute_logit_lens=True,
        )
        catalogs[layer_idx] = cat
        cat_path = out_dir / f"neuron_poles_{slug}_L{layer_idx}.json"
        cat_path.write_text(dump_neuron_pole_catalog_json(cat), encoding="utf-8")
        print(
            f"[discover] L{layer_idx} done in {time.perf_counter() - t0:.1f}s | mlp_dim={cat.mlp_dim} "
            f"| sparse curve={[(pt.top_k, round(pt.eval_auroc_full, 3), round(pt.eval_auroc_tail_p99, 3), round(pt.ood_auroc_full or 0.0, 3)) for pt in cat.sparse_eval_curve]}",
            flush=True,
        )

        # Goodfire-style KL divergence extreme-sparsity measurement on eval_pairs
        t1 = time.perf_counter()
        kl_rep = measure_tail_kl_sparsity(
            model,
            tokenizer,
            cat,
            eval_bad_texts=eval_bad,
            eval_good_texts=eval_good,
            top_k=min(32, sum(1 for p in cat.poles if p.polarity == "stiff_mtl")),
            batch_size=4,
            max_length=256,
            random_seed=args.random_seed,
        )
        kl_reports[layer_idx] = kl_rep
        (out_dir / f"tail_kl_{slug}_L{layer_idx}.json").write_text(
            json.dumps(kl_rep.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[kl] L{layer_idx} in {time.perf_counter() - t1:.1f}s | "
            f"bad_p99={kl_rep.kl_bad_p99:.5f} ({kl_rep.kl_bad_p99_fraction*100:.1f}% of full), "
            f"bad_p95={kl_rep.kl_bad_p95:.5f} ({kl_rep.kl_bad_p95_fraction*100:.1f}% of full), "
            f"bad_full={kl_rep.kl_bad_full:.5f}, good_full={kl_rep.kl_good_full:.5f}, "
            f"rand_full={kl_rep.kl_bad_random_full:.5f}",
            flush=True,
        )

    if args.discover_only:
        return 0

    # ---- Stage 2: Surgical Causal Showdown on Stress + Continuity ----
    backend = _build_greedy_backend(model, tokenizer, pad_id, args)
    telemetry: list[dict[str, Any]] = []

    def _make_stiff_specs(cat: Any, k: int, thr_field: str) -> list[NeuronPoleSpec]:
        stiff = [p for p in cat.poles if p.polarity == "stiff_mtl"][:k]
        return [
            NeuronPoleSpec(
                neuron_id=p.neuron_id,
                sign=p.sign,
                polarity="stiff_mtl",
                threshold=0.0 if thr_field == "zero" else float(getattr(p, thr_field)),
                scale=max(0.1, float(p.std_all)),
            )
            for p in stiff
        ]

    def _make_dual_specs(cat: Any, k: int) -> list[NeuronPoleSpec]:
        stiff = [p for p in cat.poles if p.polarity == "stiff_mtl"][:k]
        good = [p for p in cat.poles if p.polarity == "natural_prose"][:k]
        return [
            NeuronPoleSpec(p.neuron_id, p.sign, "stiff_mtl", threshold=0.0, scale=max(0.1, float(p.std_all)))
            for p in stiff
        ] + [
            NeuronPoleSpec(p.neuron_id, p.sign, "natural_prose", threshold=0.0, scale=max(0.1, float(p.std_all)))
            for p in good
        ]

    # Build causal arm plan across discovered layers
    # (arm_tag, layer_idx, mode, alpha, specs, run_on_continuity)
    arms: list[tuple[str, int, str, float, Sequence[NeuronPoleSpec], bool]] = []
    if 11 in catalogs:
        c11 = catalogs[11]
        all_sig_11 = {p.neuron_id for p in c11.poles}
        arms.append(("L11_tail_zero_p99_k32", 11, "tail_zero", 1.0, _make_stiff_specs(c11, 32, "p99"), True))
        arms.append(("L11_tail_zero_p95_k32", 11, "tail_zero", 1.0, _make_stiff_specs(c11, 32, "p95"), True))
        arms.append(("L11_full_ablate_k32", 11, "tail_zero", 1.0, _make_stiff_specs(c11, 32, "zero"), True))
        dual_32 = _make_dual_specs(c11, 32)
        arms.append(("L11_pole_steer_k32_a0p5", 11, "pole_steer", 0.5, dual_32, True))
        arms.append(("L11_pole_steer_k32_a1p2", 11, "pole_steer", 1.2, dual_32, True))
        arms.append(("L11_pole_steer_k32_neg0p8", 11, "pole_steer", -0.8, dual_32, False))
        arms.append(("L11_pole_steer_k64_a0p4", 11, "pole_steer", 0.4, _make_dual_specs(c11, 64), True))
        rand_dual_32 = select_random_pole_specs(
            c11.mlp_dim, dual_32, exclude_neuron_ids=all_sig_11, seed=args.random_seed
        )
        arms.append(("L11_rand_pole_steer_k32_a1p2", 11, "pole_steer", 1.2, rand_dual_32, True))
    if 26 in catalogs:
        c26 = catalogs[26]
        arms.append(("L26_tail_zero_p95_k32", 26, "tail_zero", 1.0, _make_stiff_specs(c26, 32, "p95"), False))
        arms.append(("L26_full_ablate_k32", 26, "tail_zero", 1.0, _make_stiff_specs(c26, 32, "zero"), False))
        arms.append(("L26_pole_steer_k32_a0p4", 26, "pole_steer", 0.4, _make_dual_specs(c26, 32), True))

    suite_list: list[tuple[str, Any, bool]] = [("stress", stress_doc, False)]
    if cont_doc is not None:
        suite_list.append(("continuity", cont_doc, True))

    for suite_name, doc, is_cont in suite_list:
        suite_dir = out_dir / f"causal_{suite_name}"
        suite_dir.mkdir(parents=True, exist_ok=True)
        for tag, l_idx, mode, alpha, specs, run_cont in arms:
            if is_cont and not run_cont:
                continue
            out_path = suite_dir / f"{suite_name}_{slug}_{tag}.jsonl"
            t0 = time.perf_counter()
            with NeuronPoleInterventionContext(
                model,
                layer_index=l_idx,
                specs=specs,
                mode=mode,  # type: ignore[arg-type]
                alpha=alpha,
                apply_to="generation",
            ) as ctx:
                cfg = TranslateConfig(
                    max_chunk_chars=args.max_chunk_chars,
                    max_chunk_paragraphs=args.max_chunk_paragraphs,
                    rolling_tail_paragraphs=args.rolling_tail,
                    source_lang=doc.source_lang,
                    genre=doc.genre,
                )
                scored, res = translate_document(doc, backend, config=cfg)
            dt = time.perf_counter() - t0
            out_path.write_text(dump_jsonl(scored), encoding="utf-8")
            rec = {
                "suite": suite_name,
                "tag": tag,
                "layer": l_idx,
                "mode": mode,
                "alpha": alpha,
                "num_specs": len(specs),
                "spikes_triggered": ctx.spikes_triggered,
                "tokens_modified": ctx.tokens_modified,
                "warnings": len(res.warnings),
                "elapsed_s": round(dt, 1),
                "output_file": out_path.name,
            }
            telemetry.append(rec)
            print(
                f"[causal:{suite_name}] {tag:28s} | {dt:5.1f}s | spikes={ctx.spikes_triggered:5d} "
                f"| mod_tok={ctx.tokens_modified:4d} | warn={len(res.warnings)}",
                flush=True,
            )

    (out_dir / "neuron_causal_telemetry.json").write_text(
        json.dumps(telemetry, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[done] Saved all Experiment 3 neuron-pole artifacts -> {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Experiment 3: Native Gated-MLP Neuron-Poles vs. SAE vs. CAA Colab runner."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--pairs-jsonl", required=True)
    parser.add_argument("--stress-jsonl", required=True)
    parser.add_argument("--continuity-jsonl", default=None)
    parser.add_argument("--layers", default="11,26")
    parser.add_argument(
        "--caa-direction",
        action="append",
        default=[],
        help="Optional LAYER=PATH to DirectionArtifact JSON for CAA cosine alignment.",
    )
    parser.add_argument("--top-n-per-polarity", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--rolling-tail", type=int, default=3)
    parser.add_argument("--max-chunk-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-chars", type=int, default=1200)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    _bootstrap_environment()
    return _run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
