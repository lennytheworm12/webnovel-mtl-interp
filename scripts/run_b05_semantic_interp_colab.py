#!/usr/bin/env python3
"""Phase B0.5 Colab Runner: Behavioral Triage (Tests A-H), 48-Layer Logit Lens, Source Perturbation & Causal Patching.

Designed for single-model-load execution on Colab A100 (BF16) or L4 (4-bit NF4) with any
frozen checkpoint (e.g., ``SVD a050``, ``MP k=4``, or ``Base 12B``):

Subcommands:
1. ``triage``:
   - Runs Behavioral Tests A-H (Full, MCQ, Open QA, Local sentence, Context-aware single sentence,
     Oracle hint, Self-detect, Self-repair) + Context-Aware 2-Sentence Windowed Translation across
     all verified ``SemanticCheckCase`` records and saves structured JSONL outputs + token telemetry.
2. ``logit-lens-perturb``:
   - Runs 48-layer Logit Lens (tracking ``log P(correct) - log P(wrong)`` and ``late_layer_drop``)
     under ``original``, ``oracle_hint``, and ``clue_frontloaded`` conditions, plus Experiment 3
     Source-vs-Prefix perturbation sensitivity across all curated mechanistic-spec cases.
3. ``patch``:
   - Runs Experiment 2 Aligned Causal Activation Patching (``oracle_hint -> original`` and optionally
     ``clue_frontloaded -> original``) sweeping all decoder layers (``residual``) plus ``attn`` & ``mlp``
     decomposition on top layers, with matched-norm random & wrong-hint controls and greedy generation checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
import zipfile
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colab_model_utils import (  # noqa: E402
    _format_eos_token_ids,
    _load_4bit_model,
    _normalize_token_ids,
    _resolve_hf_token,
    _resolve_pad_token_id,
    _should_add_special_tokens,
)


def _sanitize_slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower() or "model"


def _resolve_adapter_dir(adapter_path: str) -> Path:
    p = Path(adapter_path)
    if p.is_dir():
        return p
    if p.is_file() and p.suffix.lower() == ".zip":
        dest = Path(f"/content/b05_adapter_{p.stem}")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(dest)
        if (dest / "adapter_config.json").is_file():
            return dest
        for sub in dest.rglob("adapter_config.json"):
            return sub.parent
        raise FileNotFoundError(f"adapter_config.json not found inside {p}")
    raise FileNotFoundError(f"Adapter path not found: {p}")


def _load_model(args: argparse.Namespace) -> tuple[Any, Any, int]:
    import torch
    import transformers
    from transformers import AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase B0.5 runner")

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    use_bf16 = (args.precision == "bf16") or (
        args.precision == "auto" and total_vram_gb >= 36.0 and cc_major >= 8
    )

    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, token=hf_token, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = _normalize_token_ids(tokenizer.eos_token_id)[0]

    if use_bf16:
        print(f"[model] Loading {args.model} in bf16 on {total_vram_gb:.1f}GB GPU...", flush=True)
        model = None
        last_err: Exception | None = None
        for loader_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            loader_cls = getattr(transformers, loader_name, None)
            if loader_cls is None:
                continue
            try:
                model = loader_cls.from_pretrained(
                    args.model,
                    dtype=compute_dtype,
                    revision=args.revision,
                    device_map="auto",
                    token=hf_token,
                    trust_remote_code=args.trust_remote_code,
                )
                break
            except ValueError as exc:
                last_err = exc
        if model is None:
            raise last_err or RuntimeError(f"Could not load {args.model} in bf16")
    else:
        print(f"[model] Loading {args.model} in 4-bit NF4 on {total_vram_gb:.1f}GB GPU...", flush=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = _load_4bit_model(
            args.model,
            quantization_config=bnb_config,
            compute_dtype=compute_dtype,
            revision=args.revision,
            hf_token=hf_token,
            trust_remote_code=args.trust_remote_code,
        )

    if args.adapter:
        from peft import PeftModel

        adapter_dir = _resolve_adapter_dir(args.adapter)
        print(f"[adapter] Loading PEFT adapter from {adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        if use_bf16 and args.merge_adapter:
            print("[adapter] Merging LoRA adapter into bf16 base weights...", flush=True)
            model = model.merge_and_unload()

    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, tokenizer, _resolve_pad_token_id(tokenizer, model)


def _format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str, *, enable_thinking: bool = False) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _greedy_complete(
    model: Any,
    tokenizer: Any,
    pad_id: int,
    system_prompt: str,
    user_prompt: str,
    *,
    max_new_tokens: int = 512,
    repetition_penalty: float = 1.08,
    enable_thinking: bool = False,
) -> tuple[str, int, int]:
    import torch

    prompt_text = _format_chat_prompt(tokenizer, system_prompt, user_prompt, enable_thinking=enable_thinking)
    add_spec = _should_add_special_tokens(prompt_text, tokenizer.bos_token)
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=add_spec).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])
    eos_ids = _normalize_token_ids(
        tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)
    )
    eos_stop = _format_eos_token_ids(eos_ids)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": pad_id,
        "do_sample": False,
    }
    if eos_stop is not None:
        gen_kwargs["eos_token_id"] = eos_stop
    with torch.no_grad():
        out_ids = model.generate(**inputs, **gen_kwargs)
    new_ids = out_ids[0][prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), prompt_len, int(new_ids.shape[0])


def _cmd_triage(args: argparse.Namespace) -> int:
    from webnovel_tl.semantic_diag import (
        build_context_aware_window_prompts,
        build_test_a_full_scene,
        build_test_b_mcq,
        build_test_c_open_qa,
        build_test_d_local_sentence,
        build_test_e_contextual_sentence,
        build_test_f_oracle_hint,
        build_test_g_self_detect,
        build_test_h_self_repair,
        load_semantic_cases_jsonl,
    )

    cases = load_semantic_cases_jsonl(Path(args.cases_jsonl).read_text(encoding="utf-8-sig"))
    if args.curated_only:
        cases = tuple(c for c in cases if c.has_mechanistic_probe_spec or c.mcq_options or c.oracle_hint)
    if args.max_cases > 0:
        cases = cases[: int(args.max_cases)]

    model, tokenizer, pad_id = _load_model(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)

    # Cache scene-level outputs (Test A full scene + windowed translation) so multi-check scenes run once.
    scene_full_cache: dict[str, str] = {}
    scene_window_cache: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, c in enumerate(cases, start=1):
        rec: dict[str, Any] = {
            "case_id": c.case_id,
            "scene_id": c.scene_id,
            "family": c.family,
            "archetype": c.archetype,
            "is_persistent_failure": c.is_persistent_failure,
            "check_text": c.check_text,
            "outputs": {},
        }
        # Test A: full scene (cached per scene)
        if c.scene_id not in scene_full_cache:
            if c.baseline_translation_off and args.reuse_baseline_off:
                scene_full_cache[c.scene_id] = c.baseline_translation_off
            else:
                txt, _, _ = _greedy_complete(
                    model, tokenizer, pad_id, *build_test_a_full_scene(c.source_ko),
                    max_new_tokens=args.max_new_tokens,
                )
                scene_full_cache[c.scene_id] = txt
        rec["outputs"]["test_a_full"] = scene_full_cache[c.scene_id]

        # Test B (MCQ) & Test C (Open QA) when curated questions exist
        if c.mcq_question and c.mcq_options:
            txt_b, _, _ = _greedy_complete(
                model, tokenizer, pad_id, *build_test_b_mcq(c.source_ko, c.mcq_question, c.mcq_options),
                max_new_tokens=192,
            )
            txt_c, _, _ = _greedy_complete(
                model, tokenizer, pad_id, *build_test_c_open_qa(c.source_ko, c.mcq_question),
                max_new_tokens=192,
            )
            rec["outputs"]["test_b_mcq"] = txt_b
            rec["outputs"]["test_c_open_qa"] = txt_c

        # Test D (isolated sentence) & Test E (contextual single sentence)
        txt_d, _, _ = _greedy_complete(
            model, tokenizer, pad_id, *build_test_d_local_sentence(c.target_sentence_ko),
            max_new_tokens=256,
        )
        txt_e, _, _ = _greedy_complete(
            model, tokenizer, pad_id, *build_test_e_contextual_sentence(c.source_ko, c.target_sentence_ko),
            max_new_tokens=256,
        )
        rec["outputs"]["test_d_local"] = txt_d
        rec["outputs"]["test_e_contextual_local"] = txt_e

        # Test F (oracle semantic hint)
        if c.oracle_hint:
            txt_f, _, _ = _greedy_complete(
                model, tokenizer, pad_id, *build_test_f_oracle_hint(c.source_ko, c.oracle_hint),
                max_new_tokens=args.max_new_tokens,
            )
            rec["outputs"]["test_f_oracle_hint"] = txt_f

        # Test G (self-detect) & Test H (self-repair) on Test A draft
        draft_en = rec["outputs"]["test_a_full"]
        if draft_en:
            txt_g, _, _ = _greedy_complete(
                model, tokenizer, pad_id, *build_test_g_self_detect(c.source_ko, draft_en),
                max_new_tokens=384,
            )
            txt_h, _, _ = _greedy_complete(
                model, tokenizer, pad_id, *build_test_h_self_repair(c.source_ko, draft_en, detected_issue=txt_g),
                max_new_tokens=args.max_new_tokens,
            )
            rec["outputs"]["test_g_self_detect"] = txt_g
            rec["outputs"]["test_h_self_repair"] = txt_h

        # Procedural test: Context-aware 2-sentence windowed translation (cached per scene)
        if args.run_windowed and c.scene_id not in scene_window_cache:
            tail: list[str] = []
            windows = build_context_aware_window_prompts(c.source_ko, window_sentences=int(args.window_sentences))
            assembled: list[str] = []
            for win_i in range(len(windows)):
                cur_prompts = build_context_aware_window_prompts(
                    c.source_ko,
                    window_sentences=int(args.window_sentences),
                    rolling_en_tail=tail[-2:],
                )
                sys_p, usr_p, _ = cur_prompts[win_i]
                part_en, _, _ = _greedy_complete(model, tokenizer, pad_id, sys_p, usr_p, max_new_tokens=320)
                assembled.append(part_en)
                tail.append(part_en)
            scene_window_cache[c.scene_id] = " ".join(assembled).strip()
        if c.scene_id in scene_window_cache:
            rec["outputs"]["proc_context_windowed"] = scene_window_cache[c.scene_id]

        records.append(rec)
        print(f"[triage {idx:2d}/{len(cases)}] {c.case_id} ({c.archetype}) done ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_path = out_dir / f"b05_triage_{slug}.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"[triage] Saved {len(records)} triage records -> {out_path}", flush=True)
    return 0


def _cmd_logit_lens_perturb(args: argparse.Namespace) -> int:
    from webnovel_tl.grounding import (
        compute_decision_logit_lens,
        dump_logit_lens_json,
        dump_perturbation_json,
        measure_source_vs_prefix_grounding,
    )
    from webnovel_tl.semantic_diag import (
        build_test_a_full_scene,
        build_test_f_oracle_hint,
        load_semantic_cases_jsonl,
    )

    cases = [c for c in load_semantic_cases_jsonl(Path(args.cases_jsonl).read_text(encoding="utf-8-sig")) if c.has_mechanistic_probe_spec]
    if not cases:
        raise ValueError("No cases with mechanistic probe specs found in --cases-jsonl")

    model, tokenizer, _ = _load_model(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)

    summary_rows: list[dict[str, Any]] = []
    for c in cases:
        base_prompt = _format_chat_prompt(tokenizer, *build_test_a_full_scene(c.source_ko))
        add_spec = _should_add_special_tokens(base_prompt, tokenizer.bos_token)

        cond_prompts: dict[str, str] = {"original": base_prompt}
        if c.oracle_hint:
            cond_prompts["oracle_hint"] = _format_chat_prompt(
                tokenizer, *build_test_f_oracle_hint(c.source_ko, c.oracle_hint)
            )
        if c.wrong_hint:
            cond_prompts["wrong_hint"] = _format_chat_prompt(
                tokenizer, *build_test_f_oracle_hint(c.source_ko, c.wrong_hint)
            )
        for pname, psrc in c.perturbed_sources:
            cond_prompts[pname] = _format_chat_prompt(tokenizer, *build_test_a_full_scene(psrc))

        # 1. Layerwise Logit Lens on original + oracle_hint + clue_frontloaded
        ll_summary: dict[str, Any] = {}
        for cond in ("original", "oracle_hint", "clue_frontloaded"):
            if cond not in cond_prompts:
                continue
            trace = compute_decision_logit_lens(
                model,
                tokenizer,
                case_id=c.case_id,
                model_id=args.model,
                condition=cond,
                prompt_text=cond_prompts[cond],
                decision_prefix=c.decision_prefix,
                correct_continuations=c.correct_continuations,
                wrong_continuations=c.wrong_continuations,
                add_special_tokens=add_spec,
                metadata={"slug": slug, "archetype": c.archetype},
            )
            (out_dir / f"logit_lens_{slug}_{c.case_id}_{cond}.json").write_text(
                dump_logit_lens_json(trace), encoding="utf-8"
            )
            ll_summary[cond] = {
                "peak_layer": trace.peak_correct_layer,
                "peak_margin": round(trace.peak_margin, 3),
                "final_margin": round(trace.final_margin, 3),
                "late_layer_drop": round(trace.late_layer_drop, 3),
            }

        # 2. Source-vs-Prefix Perturbation Sensitivity (Exp 3)
        pert = measure_source_vs_prefix_grounding(
            model,
            tokenizer,
            case_id=c.case_id,
            model_id=args.model,
            condition_prompts=cond_prompts,
            decision_prefix=c.decision_prefix,
            correct_continuations=c.correct_continuations,
            wrong_continuations=c.wrong_continuations,
            add_special_tokens=add_spec,
            metadata={"slug": slug, "archetype": c.archetype},
        )
        (out_dir / f"perturb_{slug}_{c.case_id}.json").write_text(
            dump_perturbation_json(pert), encoding="utf-8"
        )
        row = {
            "case_id": c.case_id,
            "archetype": c.archetype,
            "logit_lens": ll_summary,
            "condition_margins": dict(pert.condition_margins),
            "source_sensitivity": pert.source_sensitivity,
            "frontload_gain": pert.frontload_gain,
            "hint_gain": pert.hint_gain,
        }
        summary_rows.append(row)
        print(
            f"[grounding] {c.case_id:9s} | orig={pert.condition_margins['original']:+.2f} | "
            f"hint_gain={pert.hint_gain} | frontload={pert.frontload_gain} | "
            f"orig_LL_drop={ll_summary['original']['late_layer_drop']:+.2f} (peak L{ll_summary['original']['peak_layer']})",
            flush=True,
        )

    (out_dir / f"grounding_summary_{slug}.json").write_text(
        json.dumps({"slug": slug, "model": args.model, "cases": summary_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


def _cmd_patch(args: argparse.Namespace) -> int:
    from webnovel_tl.patching import (
        dump_patching_report_json,
        run_causal_activation_patching,
    )
    from webnovel_tl.semantic_diag import (
        build_test_a_full_scene,
        build_test_f_oracle_hint,
        load_semantic_cases_jsonl,
    )

    cases = [c for c in load_semantic_cases_jsonl(Path(args.cases_jsonl).read_text(encoding="utf-8-sig")) if c.has_mechanistic_probe_spec]
    if not cases:
        raise ValueError("No cases with mechanistic probe specs found in --cases-jsonl")

    model, tokenizer, _ = _load_model(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)
    components = tuple(x.strip() for x in args.components.split(",") if x.strip())

    summary_rows: list[dict[str, Any]] = []
    for c in cases:
        base_prompt = _format_chat_prompt(tokenizer, *build_test_a_full_scene(c.source_ko))
        add_spec = _should_add_special_tokens(base_prompt, tokenizer.bos_token)
        pert_map = dict(c.perturbed_sources)

        if args.donor_mode == "clue_frontloaded" and "clue_frontloaded" in pert_map:
            donor_prompt = _format_chat_prompt(tokenizer, *build_test_a_full_scene(pert_map["clue_frontloaded"]))
            donor_cond = "clue_frontloaded"
        elif c.oracle_hint:
            donor_prompt = _format_chat_prompt(tokenizer, *build_test_f_oracle_hint(c.source_ko, c.oracle_hint))
            donor_cond = "oracle_hint"
        else:
            continue

        wrong_prompt = (
            _format_chat_prompt(tokenizer, *build_test_f_oracle_hint(c.source_ko, c.wrong_hint))
            if c.wrong_hint
            else None
        )
        rep = run_causal_activation_patching(
            model,
            tokenizer,
            case_id=c.case_id,
            model_id=args.model,
            baseline_prompt=base_prompt,
            donor_prompt=donor_prompt,
            decision_prefix=c.decision_prefix,
            correct_continuations=c.correct_continuations,
            wrong_continuations=c.wrong_continuations,
            donor_condition=donor_cond,
            wrong_hint_prompt=wrong_prompt,
            components=components,  # type: ignore[arg-type]
            patch_positions=int(args.patch_positions),
            control_top_k=int(args.control_top_k),
            verify_generation=bool(args.verify_generation),
            add_special_tokens=add_spec,
            seed=int(args.seed),
            metadata={"slug": slug, "archetype": c.archetype},
        )
        (out_dir / f"patch_{slug}_{c.case_id}_{donor_cond}.json").write_text(
            dump_patching_report_json(rep), encoding="utf-8"
        )
        best = next(r for r in rep.results if r.layer_index == rep.best_layer and r.component == rep.best_component)
        summary_rows.append(
            {
                "case_id": c.case_id,
                "donor_condition": donor_cond,
                "baseline_margin": rep.baseline_margin,
                "donor_margin": rep.donor_margin,
                "best_layer": rep.best_layer,
                "best_component": rep.best_component,
                "best_margin_gain": rep.best_margin_gain,
                "best_recovery_fraction": rep.best_recovery_fraction,
                "control_random_margin": best.control_random_margin,
                "control_wrong_hint_margin": best.control_wrong_hint_margin,
            }
        )
        print(
            f"[patch] {c.case_id:9s} ({donor_cond}) | base={rep.baseline_margin:+.2f} donor={rep.donor_margin:+.2f} | "
            f"best=L{rep.best_layer}:{rep.best_component} gain={rep.best_margin_gain:+.2f} "
            f"rec={rep.best_recovery_fraction} | rnd={best.control_random_margin} wh={best.control_wrong_hint_margin}",
            flush=True,
        )

    (out_dir / f"patching_summary_{slug}.json").write_text(
        json.dumps({"slug": slug, "model": args.model, "cases": summary_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase B0.5 Semantic Error Localization & Causal Patching Runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=True)
        p.add_argument("--adapter", default=None)
        p.add_argument("--slug", default=None)
        p.add_argument("--revision", default=None)
        p.add_argument("--trust-remote-code", action="store_true")
        p.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto")
        p.add_argument("--merge-adapter", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--cases-jsonl", required=True)
        p.add_argument("--output-dir", required=True)
        p.add_argument("--seed", type=int, default=42)

    p1 = sub.add_parser("triage", help="Run Behavioral Tests A-H + context-aware windowed translation.")
    _add_common(p1)
    p1.add_argument("--curated-only", action="store_true")
    p1.add_argument("--max-cases", type=int, default=0)
    p1.add_argument("--reuse-baseline-off", action=argparse.BooleanOptionalAction, default=True)
    p1.add_argument("--run-windowed", action=argparse.BooleanOptionalAction, default=True)
    p1.add_argument("--window-sentences", type=int, default=2)
    p1.add_argument("--max-new-tokens", type=int, default=640)

    p2 = sub.add_parser("logit-lens-perturb", help="Run 48-layer Logit Lens + source/prefix perturbation analysis.")
    _add_common(p2)

    p3 = sub.add_parser("patch", help="Run aligned causal activation patching with random & wrong-hint controls.")
    _add_common(p3)
    p3.add_argument("--donor-mode", choices=["oracle_hint", "clue_frontloaded"], default="oracle_hint")
    p3.add_argument("--components", default="residual,attn,mlp")
    p3.add_argument("--patch-positions", type=int, default=1)
    p3.add_argument("--control-top-k", type=int, default=4)
    p3.add_argument("--verify-generation", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args(argv)
    if args.command == "triage":
        return _cmd_triage(args)
    if args.command == "logit-lens-perturb":
        return _cmd_logit_lens_perturb(args)
    if args.command == "patch":
        return _cmd_patch(args)
    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
