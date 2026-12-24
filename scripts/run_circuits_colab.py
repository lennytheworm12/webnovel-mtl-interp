#!/usr/bin/env python3
"""Colab GPU runner for Experiment 4: Attention-vs-MLP Circuit Attribution & Multi-Knob Combo Steering.

Stage 1 — Direct Circuit Attribution:
1. 42-layer Attention vs. MLP attribution + top-4 layer individual Attention Head decomposition
   onto canonical L11 CAA and L26 CAA directions (on held-out ``probe_eval`` pairs).
2. Live **MTL-Anchoring Circuit Attribution**: compares identical Stress Korean prompts under
   From-Scratch vs. Bilingual MTL-Repair (last prompt token) to pinpoint which Attention Heads
   and MLP blocks inject stiffness when rough MTL sits in context.
3. Fits dedicated sub-factor CAA directions (``idiom_calque``, ``dialogue_honorific``,
   ``syntax_rhythm``) at BOTH L11 and L26.

Stage 2 — Independent Sub-Factor Knobs & Multi-Layer Combo Steering:
Runs surgical generation-time sweeps on Stress (24 segs) + Continuity (48 segs), including:
- Independent L11 sub-factor knobs (``dialogue_honorific``, ``idiom_calque``, ``syntax_rhythm``)
- Multi-layer combos stacking L11 (Voice / Dialogue) + L26 (Idiom / CAA) simultaneously
- Matched multi-layer random control
- Bilingual MTL-Repair multi-layer combo arms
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


def _format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _build_greedy_backend(model: Any, tokenizer: Any, pad_id: int, args: argparse.Namespace) -> Any:
    import torch

    eos_ids = _normalize_token_ids(
        tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)
    )
    eos_stop = _format_eos_token_ids(eos_ids)

    class _GreedyBackend:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            prompt_text = _format_chat_prompt(tokenizer, system_prompt, user_prompt)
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


def _extract_layer_means(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 8,
    max_length: int = 384,
) -> dict[int, list[list[float]]]:
    import torch
    from webnovel_tl.interp import extract_residual_activations

    first_param = next(model.parameters(), None)
    input_device = first_param.device if first_param is not None else torch.device("cpu")
    out: dict[int, list[list[float]]] = {l: [] for l in layer_indices}
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(input_device)
        attn_mask = enc["attention_mask"].to(input_device)
        acts = extract_residual_activations(
            model,
            input_ids,
            attention_mask=attn_mask,
            layer_indices=layer_indices,
            pooling="mean",
        )
        for l_idx in layer_indices:
            mat = acts[l_idx]
            if isinstance(mat, torch.Tensor):
                out[l_idx].extend(mat.cpu().tolist())
            else:
                out[l_idx].extend(mat)
    return out


def _run_all(args: argparse.Namespace) -> int:
    from webnovel_tl import (
        ContrastiveSplit,
        LayerSteeringDirective,
        MultiLayerSteeringContext,
        RepairConfig,
        RepairMode,
        SubFactor,
        TranslateConfig,
        attribute_attention_vs_mlp,
        build_bilingual_repair_messages,
        compute_cosine_matrix,
        dump_circuit_report_json,
        dump_direction_json,
        dump_jsonl,
        fit_caa_direction,
        load_contrastive_jsonl,
        load_direction_json,
        load_jsonl,
        random_unit_direction,
        repair_document,
        translate_document,
    )
    from webnovel_tl.translate import build_translation_messages

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)

    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]
    eval_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]
    eval_bad = [p.bad_en for p in eval_pairs]
    eval_good = [p.good_en for p in eval_pairs]

    stress_doc = load_jsonl(Path(args.stress_jsonl).read_text(encoding="utf-8-sig"))
    cont_doc = (
        load_jsonl(Path(args.continuity_jsonl).read_text(encoding="utf-8-sig"))
        if args.continuity_jsonl
        else None
    )

    dir_l11 = load_direction_json(Path(args.dir_l11).read_text(encoding="utf-8"))
    dir_l26 = load_direction_json(Path(args.dir_l26).read_text(encoding="utf-8"))

    model, tokenizer, _, pad_id = _load_model_and_tokenizer(args)

    # ---- Stage 1A: Attention vs. MLP Attribution + Per-Head Decomposition (L11 & L26) ----
    for label, d_art in (("L11", dir_l11), ("L26", dir_l26)):
        t0 = time.perf_counter()
        rep = attribute_attention_vs_mlp(
            model,
            tokenizer,
            model_id=args.model,
            direction=d_art,
            bad_texts=eval_bad,
            good_texts=eval_good,
            comparison_kind="contrastive_eval",
            pooling="mean",
            top_attn_layers_for_heads=4,
            batch_size=args.batch_size,
            max_length=384,
        )
        p_out = out_dir / f"circuit_attr_{slug}_{label}_contrastive.json"
        p_out.write_text(dump_circuit_report_json(rep), encoding="utf-8")
        top_h = [(h.head_label, round(h.contrib, 3)) for h in rep.heads[:6]]
        print(
            f"[circuit:{label}:eval] in {time.perf_counter() - t0:.1f}s | "
            f"total_attn={rep.total_attn_contrib:+.3f}, total_mlp={rep.total_mlp_contrib:+.3f} "
            f"(attn_abs_share={rep.attn_abs_share*100:.1f}%) | top_heads={top_h}",
            flush=True,
        )

    # ---- Stage 1B: Live MTL-Anchoring Prompt Attribution (From-Scratch vs Bilingual MTL-Repair) ----
    t_anc = time.perf_counter()
    fs_prompts: list[str] = []
    bi_prompts: list[str] = []
    for seg in stress_doc.segments:
        if not seg.mtl:
            continue
        fs_sys, fs_usr = build_translation_messages(
            [seg.raw],
            active_glossary=stress_doc.glossary,
            prev_summary=stress_doc.prev_summary,
            source_lang=stress_doc.source_lang,
            genre=stress_doc.genre,
        )
        bi_sys, bi_usr = build_bilingual_repair_messages(
            [seg.raw],
            [seg.mtl],
            active_glossary=stress_doc.glossary,
            prev_summary=stress_doc.prev_summary,
            source_lang=stress_doc.source_lang,
            genre=stress_doc.genre,
        )
        fs_prompts.append(_format_chat_prompt(tokenizer, fs_sys, fs_usr))
        bi_prompts.append(_format_chat_prompt(tokenizer, bi_sys, bi_usr))

    anc_rep_l11 = attribute_attention_vs_mlp(
        model,
        tokenizer,
        model_id=args.model,
        direction=dir_l11,
        bad_texts=bi_prompts,   # Bilingual MTL-Repair prompt (anchored toward stiff MTL)
        good_texts=fs_prompts,  # From-Scratch prompt (unanchored)
        comparison_kind="mtl_anchoring_prompt",
        pooling="last_token",
        top_attn_layers_for_heads=4,
        batch_size=4,
        max_length=768,
    )
    (out_dir / f"circuit_attr_{slug}_L11_mtl_anchoring.json").write_text(
        dump_circuit_report_json(anc_rep_l11), encoding="utf-8"
    )
    top_anc_h = [(h.head_label, round(h.contrib, 3)) for h in anc_rep_l11.heads[:6]]
    print(
        f"[circuit:L11:anchoring] in {time.perf_counter() - t_anc:.1f}s | "
        f"total_attn={anc_rep_l11.total_attn_contrib:+.3f}, total_mlp={anc_rep_l11.total_mlp_contrib:+.3f} "
        f"(attn_abs_share={anc_rep_l11.attn_abs_share*100:.1f}%) | top_heads={top_anc_h}",
        flush=True,
    )

    # ---- Stage 1C: Fit Sub-Factor CAA Directions at L11 and L26 ----
    t_sub = time.perf_counter()
    sub_dirs: dict[tuple[int, str], Any] = {}
    sub_cos_summary: dict[str, Any] = {}
    for sf in (SubFactor.IDIOM_CALQUE, SubFactor.DIALOGUE_HONORIFIC, SubFactor.SYNTAX_RHYTHM):
        sf_pairs = [p for p in train_pairs if p.sub_factor == sf]
        bad_vecs = _extract_layer_means(model, tokenizer, [p.bad_en for p in sf_pairs], [11, 26], batch_size=args.batch_size)
        good_vecs = _extract_layer_means(model, tokenizer, [p.good_en for p in sf_pairs], [11, 26], batch_size=args.batch_size)
        for l_idx in (11, 26):
            art, _metrics = fit_caa_direction(
                good_vecs[l_idx],
                bad_vecs[l_idx],
                model_id=args.model,
                layer_index=l_idx,
                label=sf.value,
            )
            sub_dirs[(l_idx, sf.value)] = art
            (out_dir / f"direction_{slug}_L{l_idx}_{sf.value}.json").write_text(
                dump_direction_json(art), encoding="utf-8"
            )

    for l_idx, overall_art in ((11, dir_l11), (26, dir_l26)):
        mat = compute_cosine_matrix(
            {
                "overall_caa": overall_art.direction,
                "idiom_calque": sub_dirs[(l_idx, "idiom_calque")].direction,
                "dialogue_honorific": sub_dirs[(l_idx, "dialogue_honorific")].direction,
                "syntax_rhythm": sub_dirs[(l_idx, "syntax_rhythm")].direction,
            }
        )
        sub_cos_summary[f"L{l_idx}"] = mat
        print(
            f"[subfactors:L{l_idx}] cos(idiom, dialogue)={mat['idiom_calque']['dialogue_honorific']:+.3f}, "
            f"cos(idiom, syntax)={mat['idiom_calque']['syntax_rhythm']:+.3f}, "
            f"cos(dialogue, syntax)={mat['dialogue_honorific']['syntax_rhythm']:+.3f}",
            flush=True,
        )
    (out_dir / "subfactor_cosine_L11_L26.json").write_text(
        json.dumps(sub_cos_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[subfactors] Fitted L11 & L26 sub-factor knobs in {time.perf_counter() - t_sub:.1f}s", flush=True)

    # ---- Stage 2: Independent Sub-Factor Knobs & Multi-Layer Combo Steering ----
    backend = _build_greedy_backend(model, tokenizer, pad_id, args)
    rand_l11 = random_unit_direction(dir_l11.hidden_size, seed=args.random_seed)
    rand_l26 = random_unit_direction(dir_l26.hidden_size, seed=args.random_seed + 1)

    # (tag, mode, directives, run_on_continuity)
    arms: list[tuple[str, str, list[LayerSteeringDirective], bool]] = [
        # Independent L11 sub-factor knobs (causal orthogonality proof)
        ("L11_sub_dialogue_pos0p12", "from_scratch", [LayerSteeringDirective(11, sub_dirs[(11, "dialogue_honorific")], 0.12)], True),
        ("L11_sub_idiom_pos0p12", "from_scratch", [LayerSteeringDirective(11, sub_dirs[(11, "idiom_calque")], 0.12)], False),
        ("L11_sub_syntax_pos0p12", "from_scratch", [LayerSteeringDirective(11, sub_dirs[(11, "syntax_rhythm")], 0.12)], False),
        # Multi-layer combos stacking L11 + L26 simultaneously
        ("Combo_L11caa0p08_L26caa0p06", "from_scratch", [
            LayerSteeringDirective(11, dir_l11, 0.08),
            LayerSteeringDirective(26, dir_l26, 0.06),
        ], True),
        ("Combo_L11caa0p12_L26caa0p06", "from_scratch", [
            LayerSteeringDirective(11, dir_l11, 0.12),
            LayerSteeringDirective(26, dir_l26, 0.06),
        ], True),
        ("Combo_L11dial0p10_L26idiom0p06", "from_scratch", [
            LayerSteeringDirective(11, sub_dirs[(11, "dialogue_honorific")], 0.10),
            LayerSteeringDirective(26, sub_dirs[(26, "idiom_calque")], 0.06),
        ], True),
        ("Combo_L11dial0p12_L26caa0p06", "from_scratch", [
            LayerSteeringDirective(11, sub_dirs[(11, "dialogue_honorific")], 0.12),
            LayerSteeringDirective(26, dir_l26, 0.06),
        ], True),
        ("Combo_Rand_L11p10_L26p06", "from_scratch", [
            LayerSteeringDirective(11, rand_l11, 0.10, scale=dir_l11.mean_residual_norm),
            LayerSteeringDirective(26, rand_l26, 0.06, scale=dir_l26.mean_residual_norm),
        ], True),
        # Bilingual MTL-Repair combos on Stress
        ("Bi_Combo_L11dial0p08_L26caa0p06", "bilingual", [
            LayerSteeringDirective(11, sub_dirs[(11, "dialogue_honorific")], 0.08),
            LayerSteeringDirective(26, dir_l26, 0.06),
        ], False),
        ("Bi_Combo_L11caa0p06_L26caa0p06", "bilingual", [
            LayerSteeringDirective(11, dir_l11, 0.06),
            LayerSteeringDirective(26, dir_l26, 0.06),
        ], False),
    ]

    telemetry: list[dict[str, Any]] = []
    suite_list: list[tuple[str, Any, bool]] = [("stress", stress_doc, False)]
    if cont_doc is not None:
        suite_list.append(("continuity", cont_doc, True))

    for suite_name, doc, is_cont in suite_list:
        sdir = out_dir / f"combo_{suite_name}"
        sdir.mkdir(parents=True, exist_ok=True)
        for tag, mode, directives, run_cont in arms:
            if is_cont and not run_cont:
                continue
            out_path = sdir / f"{suite_name}_{slug}_{tag}.jsonl"
            t0 = time.perf_counter()
            with MultiLayerSteeringContext(model, directives):
                if mode == "from_scratch":
                    cfg = TranslateConfig(
                        max_chunk_chars=args.max_chunk_chars,
                        max_chunk_paragraphs=args.max_chunk_paragraphs,
                        rolling_tail_paragraphs=args.rolling_tail,
                        source_lang=doc.source_lang,
                        genre=doc.genre,
                    )
                    scored, res = translate_document(doc, backend, config=cfg)
                    warnings = res.warnings
                else:
                    rcfg = RepairConfig(
                        mode=RepairMode.BILINGUAL,
                        max_chunk_chars=args.max_chunk_chars,
                        max_chunk_paragraphs=args.max_chunk_paragraphs,
                        rolling_tail_paragraphs=args.rolling_tail,
                        source_lang=doc.source_lang,
                        genre=doc.genre,
                    )
                    scored, rres = repair_document(
                        doc, backend, draft_texts=[s.mtl or "" for s in doc.segments], config=rcfg
                    )
                    warnings = rres.warnings
            dt = time.perf_counter() - t0
            out_path.write_text(dump_jsonl(scored), encoding="utf-8")
            telemetry.append({
                "suite": suite_name,
                "tag": tag,
                "mode": mode,
                "elapsed_s": round(dt, 1),
                "warnings": len(warnings),
                "output_file": out_path.name,
            })
            print(f"[combo:{suite_name}] {tag:32s} | {dt:5.1f}s | warn={len(warnings)}", flush=True)

    (out_dir / "combo_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Experiment 4 complete -> {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 4: Circuit Attribution & Multi-Knob Combo Steering.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--pairs-jsonl", required=True)
    parser.add_argument("--stress-jsonl", required=True)
    parser.add_argument("--continuity-jsonl", default=None)
    parser.add_argument("--dir-l11", required=True)
    parser.add_argument("--dir-l26", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--rolling-tail", type=int, default=3)
    parser.add_argument("--max-chunk-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-chars", type=int, default=1200)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    _bootstrap_environment()
    return _run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
