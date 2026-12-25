#!/usr/bin/env python3
"""Experiment 5: Mechanistic Interpretability & Causal Stacking on Fine-Tuned Stage 3 DPO Adapter.

Stage 1 — Did 3-Stage SFT + Pure On-Policy DPO Move the Same Subspace?
- Loads base ``google/gemma-4-E4B-it`` (4-bit NF4) and attaches a PEFT LoRA adapter.
- Toggles ``model.disable_adapter()`` vs. adapter-enabled on the exact same GPU weights to measure:
  1. Direct residual shift ``E[h_DPO - h_Base] · v_Base`` along ``overall_caa``, ``dialogue_honorific``,
     ``idiom_calque``, and ``syntax_rhythm`` at L11 & L26 (on eval pairs & Stress prompts).
  2. Base-vs-DPO direction cosine alignment (did fine-tuning rotate the translationese subspace?).
  3. Base-transfer probe AUROC vs. DPO-native refitted probe AUROC on held-out pairs & OOD Stress.

Stage 2 — Causal Stacking Showdown on Stage 3 DPO:
- Benchmarks unsteered Stage 3 DPO vs. Base-transfer steering vectors vs. DPO-native refitted
  steering vectors vs. multi-layer combos vs. matched random control on public Stress & Continuity.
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


def _resolve_adapter_dir(adapter_path: str) -> Path:
    p = Path(adapter_path)
    if p.is_dir():
        return p
    if p.is_file() and p.suffix.lower() == ".zip":
        dest = Path("/content/dpo_adapter")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(dest)
        if (dest / "adapter_config.json").is_file():
            return dest
        for sub in dest.rglob("adapter_config.json"):
            return sub.parent
        raise FileNotFoundError(f"adapter_config.json not found inside {p}")
    raise FileNotFoundError(f"Adapter path not found: {p}")


def _load_model_with_adapter(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import torch
    from peft import PeftModel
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
    base_model = _load_4bit_model(
        args.model,
        quantization_config=bnb_config,
        compute_dtype=compute_dtype,
        revision=args.revision,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    adapter_dir = _resolve_adapter_dir(args.adapter)
    print(f"[adapter] Loading PEFT adapter from {adapter_dir}...", flush=True)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, tokenizer, _resolve_pad_token_id(tokenizer, model)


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


def _extract_layer_vectors(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    pooling: str = "mean",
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
        acts = extract_residual_activations(
            model,
            enc["input_ids"].to(input_device),
            attention_mask=enc["attention_mask"].to(input_device),
            layer_indices=layer_indices,
            pooling=pooling,  # type: ignore[arg-type]
        )
        for l_idx in layer_indices:
            mat = acts[l_idx]
            out[l_idx].extend(mat.cpu().tolist() if isinstance(mat, torch.Tensor) else mat)
    return out


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _mean_proj(vecs: Sequence[Sequence[float]], unit_dir: Sequence[float]) -> float:
    return sum(_dot(v, unit_dir) for v in vecs) / max(1, len(vecs))


def _run_all(args: argparse.Namespace) -> int:
    from webnovel_tl import (
        ContrastiveSplit,
        LayerSteeringDirective,
        MultiLayerSteeringContext,
        SubFactor,
        TranslateConfig,
        compute_auroc,
        compute_cosine_matrix,
        dump_direction_json,
        dump_jsonl,
        fit_caa_direction,
        load_contrastive_jsonl,
        load_direction_json,
        load_jsonl,
        random_unit_direction,
        translate_document,
    )
    from webnovel_tl.translate import build_translation_messages

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)

    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]
    eval_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]

    stress_doc = load_jsonl(Path(args.stress_jsonl).read_text(encoding="utf-8-sig"))
    cont_doc = (
        load_jsonl(Path(args.continuity_jsonl).read_text(encoding="utf-8-sig"))
        if args.continuity_jsonl
        else None
    )

    base_dirs: dict[tuple[int, str], Any] = {}
    if args.base_dir_l11 and Path(args.base_dir_l11).is_file():
        l1_art = load_direction_json(Path(args.base_dir_l11).read_text(encoding="utf-8"))
        l2_art = load_direction_json(Path(args.base_dir_l26).read_text(encoding="utf-8"))
        l1_idx, l2_idx = l1_art.layer_index, l2_art.layer_index
        base_dirs[(l1_idx, "overall_caa")] = l1_art
        base_dirs[(l2_idx, "overall_caa")] = l2_art
        for l_idx, key, path_str in (
            (l1_idx, "dialogue_honorific", args.base_dir_l11_dial),
            (l1_idx, "syntax_rhythm", args.base_dir_l11_syntax),
            (l2_idx, "idiom_calque", args.base_dir_l26_idiom),
        ):
            if path_str and Path(path_str).is_file():
                base_dirs[(l_idx, key)] = load_direction_json(Path(path_str).read_text(encoding="utf-8"))
    else:
        l1_idx = l2_idx = -1

    model, tokenizer, pad_id = _load_model_with_adapter(args)

    # ---- Stage 1: Base vs. Stage 3 DPO Representation Shift & Subspace Alignment ----
    t0 = time.perf_counter()
    tr_bad = [p.bad_en for p in train_pairs]
    tr_good = [p.good_en for p in train_pairs]
    ev_bad = [p.bad_en for p in eval_pairs]
    ev_good = [p.good_en for p in eval_pairs]
    st_bad = [s.mtl for s in stress_doc.segments if s.mtl]
    st_good = [s.human for s in stress_doc.segments if s.human]
    ev_labels = [0] * len(ev_bad) + [1] * len(ev_good)
    st_labels = [0] * len(st_bad) + [1] * len(st_good)

    if l1_idx < 0:
        from webnovel_tl.interp import resolve_text_layers_with_path

        layers_mod, layers_path = resolve_text_layers_with_path(model)
        n_layers = len(layers_mod)
        all_layers = list(range(n_layers))
        print(f"[stage1:auto] Sweeping all {n_layers} Base layers ({layers_path}) to locate L1/L2 peaks...", flush=True)
        with model.disable_adapter():
            b_tr_bad_all = _extract_layer_vectors(model, tokenizer, tr_bad, all_layers, batch_size=args.batch_size)
            b_tr_good_all = _extract_layer_vectors(model, tokenizer, tr_good, all_layers, batch_size=args.batch_size)
            b_ev_bad_all = _extract_layer_vectors(model, tokenizer, ev_bad, all_layers, batch_size=args.batch_size)
            b_ev_good_all = _extract_layer_vectors(model, tokenizer, ev_good, all_layers, batch_size=args.batch_size)
            b_st_bad_all = _extract_layer_vectors(model, tokenizer, st_bad, all_layers, batch_size=args.batch_size)
            b_st_good_all = _extract_layer_vectors(model, tokenizer, st_good, all_layers, batch_size=args.batch_size)

        sweep_rows = []
        base_caa_all: dict[int, Any] = {}
        for l_i in all_layers:
            art_i, _ = fit_caa_direction(
                b_tr_good_all[l_i], b_tr_bad_all[l_i], model_id=args.model, layer_index=l_i, label="overall_caa"
            )
            base_caa_all[l_i] = art_i
            ev_auc = compute_auroc(
                ev_labels,
                [_dot(v, art_i.direction) for v in b_ev_bad_all[l_i]] + [_dot(v, art_i.direction) for v in b_ev_good_all[l_i]],
            )
            st_auc = compute_auroc(
                st_labels,
                [_dot(v, art_i.direction) for v in b_st_bad_all[l_i]] + [_dot(v, art_i.direction) for v in b_st_good_all[l_i]],
            )
            sweep_rows.append({"layer": l_i, "caa_eval_auroc": round(ev_auc, 4), "caa_stress_auroc": round(st_auc, 4), "score": round(0.5 * (ev_auc + st_auc), 4)})

        lo1, hi1 = max(2, int(n_layers * 0.15)), min(n_layers - 2, int(n_layers * 0.45))
        lo2, hi2 = max(hi1 + 1, int(n_layers * 0.50)), min(n_layers - 2, int(n_layers * 0.78))
        l1_idx = max(range(lo1, hi1 + 1), key=lambda i: sweep_rows[i]["score"])
        l2_idx = max(range(lo2, hi2 + 1), key=lambda i: sweep_rows[i]["score"])
        print(
            f"[stage1:auto] Selected peak lobes: L1={l1_idx} (eval={sweep_rows[l1_idx]['caa_eval_auroc']}, stress={sweep_rows[l1_idx]['caa_stress_auroc']}) "
            f"| L2={l2_idx} (eval={sweep_rows[l2_idx]['caa_eval_auroc']}, stress={sweep_rows[l2_idx]['caa_stress_auroc']})",
            flush=True,
        )
        (out_dir / f"probe_sweep_{slug}_base.json").write_text(
            json.dumps({"model": args.model, "num_layers": n_layers, "l1_idx": l1_idx, "l2_idx": l2_idx, "layers": sweep_rows}, indent=2) + "\n",
            encoding="utf-8",
        )
        for li in (l1_idx, l2_idx):
            base_dirs[(li, "overall_caa")] = base_caa_all[li]
            (out_dir / f"direction_base_L{li}_overall_caa.json").write_text(dump_direction_json(base_caa_all[li]), encoding="utf-8")
            for sf in (SubFactor.IDIOM_CALQUE, SubFactor.DIALOGUE_HONORIFIC, SubFactor.SYNTAX_RHYTHM):
                idxs = [i for i, p in enumerate(train_pairs) if p.sub_factor == sf]
                sf_art, _ = fit_caa_direction(
                    [b_tr_good_all[li][i] for i in idxs],
                    [b_tr_bad_all[li][i] for i in idxs],
                    model_id=args.model,
                    layer_index=li,
                    label=sf.value,
                )
                base_dirs[(li, sf.value)] = sf_art
                (out_dir / f"direction_base_L{li}_{sf.value}.json").write_text(dump_direction_json(sf_art), encoding="utf-8")
        # Free large all-layer lists before Stage 2
        base_ev_bad = {l1_idx: b_ev_bad_all[l1_idx], l2_idx: b_ev_bad_all[l2_idx]}
        base_ev_good = {l1_idx: b_ev_good_all[l1_idx], l2_idx: b_ev_good_all[l2_idx]}
        del b_tr_bad_all, b_tr_good_all, b_ev_bad_all, b_ev_good_all, b_st_bad_all, b_st_good_all
        target_layers = [l1_idx, l2_idx]
        have_base_ev = True
    else:
        target_layers = [l1_idx, l2_idx]
        have_base_ev = False

    stress_prompts = []
    for seg in stress_doc.segments:
        sys_p, usr_p = build_translation_messages(
            [seg.raw],
            active_glossary=stress_doc.glossary,
            prev_summary=stress_doc.prev_summary,
            source_lang=stress_doc.source_lang,
            genre=stress_doc.genre,
        )
        stress_prompts.append(_format_chat_prompt(tokenizer, sys_p, usr_p))

    print("[stage1] Extracting Base (adapter disabled) eval & prompt activations...", flush=True)
    with model.disable_adapter():
        if not have_base_ev:
            base_ev_bad = _extract_layer_vectors(model, tokenizer, ev_bad, target_layers, batch_size=args.batch_size)
            base_ev_good = _extract_layer_vectors(model, tokenizer, ev_good, target_layers, batch_size=args.batch_size)
        base_prompts_last = _extract_layer_vectors(
            model, tokenizer, stress_prompts, target_layers, pooling="last", batch_size=4, max_length=768
        )

    print("[stage1] Extracting Stage 3 DPO (adapter enabled) train/eval/stress/prompt activations...", flush=True)
    dpo_tr_bad = _extract_layer_vectors(model, tokenizer, tr_bad, target_layers, batch_size=args.batch_size)
    dpo_tr_good = _extract_layer_vectors(model, tokenizer, tr_good, target_layers, batch_size=args.batch_size)
    dpo_ev_bad = _extract_layer_vectors(model, tokenizer, ev_bad, target_layers, batch_size=args.batch_size)
    dpo_ev_good = _extract_layer_vectors(model, tokenizer, ev_good, target_layers, batch_size=args.batch_size)
    dpo_st_bad = _extract_layer_vectors(model, tokenizer, st_bad, target_layers, batch_size=args.batch_size)
    dpo_st_good = _extract_layer_vectors(model, tokenizer, st_good, target_layers, batch_size=args.batch_size)
    dpo_prompts_last = _extract_layer_vectors(
        model, tokenizer, stress_prompts, target_layers, pooling="last", batch_size=4, max_length=768
    )

    # Fit DPO-native CAA & sub-factor directions at L11 and L26
    dpo_dirs: dict[tuple[int, str], Any] = {}
    for l_idx in target_layers:
        art, _ = fit_caa_direction(
            dpo_tr_good[l_idx],
            dpo_tr_bad[l_idx],
            model_id=f"{args.model}+stage3_dpo",
            layer_index=l_idx,
            label="dpo_overall_caa",
        )
        dpo_dirs[(l_idx, "overall_caa")] = art
        (out_dir / f"direction_dpo_L{l_idx}_overall_caa.json").write_text(
            dump_direction_json(art), encoding="utf-8"
        )
        for sf in (SubFactor.IDIOM_CALQUE, SubFactor.DIALOGUE_HONORIFIC, SubFactor.SYNTAX_RHYTHM):
            idxs = [i for i, p in enumerate(train_pairs) if p.sub_factor == sf]
            sf_good = [dpo_tr_good[l_idx][i] for i in idxs]
            sf_bad = [dpo_tr_bad[l_idx][i] for i in idxs]
            sf_art, _ = fit_caa_direction(
                sf_good,
                sf_bad,
                model_id=f"{args.model}+stage3_dpo",
                layer_index=l_idx,
                label=f"dpo_{sf.value}",
            )
            dpo_dirs[(l_idx, sf.value)] = sf_art
            (out_dir / f"direction_dpo_L{l_idx}_{sf.value}.json").write_text(
                dump_direction_json(sf_art), encoding="utf-8"
            )

    # Compute Base-vs-DPO geometry & representation shift summary
    shift_summary: dict[str, Any] = {"model": args.model, "l1_idx": l1_idx, "l2_idx": l2_idx, "layers": {}}

    for l_idx in target_layers:
        b_art = base_dirs[(l_idx, "overall_caa")]
        d_art = dpo_dirs[(l_idx, "overall_caa")]
        cos_base_dpo = _dot(b_art.direction, d_art.direction)

        # Projection shifts: did Stage 3 DPO move activations toward +natural_prose along Base's direction?
        base_sep = _mean_proj(base_ev_good[l_idx], b_art.direction) - _mean_proj(base_ev_bad[l_idx], b_art.direction)
        dpo_shift_on_bad = _mean_proj(dpo_ev_bad[l_idx], b_art.direction) - _mean_proj(base_ev_bad[l_idx], b_art.direction)
        dpo_shift_on_good = _mean_proj(dpo_ev_good[l_idx], b_art.direction) - _mean_proj(base_ev_good[l_idx], b_art.direction)
        dpo_shift_on_prompts = _mean_proj(dpo_prompts_last[l_idx], b_art.direction) - _mean_proj(base_prompts_last[l_idx], b_art.direction)

        # AUROC: Base direction on Base vs. Base direction transferred to DPO vs. DPO-native on DPO
        auroc_base_on_base = compute_auroc(
            ev_labels,
            [_dot(v, b_art.direction) for v in base_ev_bad[l_idx]] + [_dot(v, b_art.direction) for v in base_ev_good[l_idx]],
        )
        auroc_base_on_dpo = compute_auroc(
            ev_labels,
            [_dot(v, b_art.direction) for v in dpo_ev_bad[l_idx]] + [_dot(v, b_art.direction) for v in dpo_ev_good[l_idx]],
        )
        auroc_dpo_on_dpo = compute_auroc(
            ev_labels,
            [_dot(v, d_art.direction) for v in dpo_ev_bad[l_idx]] + [_dot(v, d_art.direction) for v in dpo_ev_good[l_idx]],
        )
        auroc_stress_base_on_dpo = compute_auroc(
            st_labels,
            [_dot(v, b_art.direction) for v in dpo_st_bad[l_idx]] + [_dot(v, b_art.direction) for v in dpo_st_good[l_idx]],
        )
        auroc_stress_dpo_on_dpo = compute_auroc(
            st_labels,
            [_dot(v, d_art.direction) for v in dpo_st_bad[l_idx]] + [_dot(v, d_art.direction) for v in dpo_st_good[l_idx]],
        )
        dpo_sub_cos = compute_cosine_matrix({
            "overall_caa": d_art.direction,
            "idiom_calque": dpo_dirs[(l_idx, "idiom_calque")].direction,
            "dialogue_honorific": dpo_dirs[(l_idx, "dialogue_honorific")].direction,
            "syntax_rhythm": dpo_dirs[(l_idx, "syntax_rhythm")].direction,
        })

        sub_transfer_cos = {}
        for k in ("dialogue_honorific", "syntax_rhythm", "idiom_calque"):
            if (l_idx, k) in base_dirs:
                sub_transfer_cos[k] = round(_dot(base_dirs[(l_idx, k)].direction, dpo_dirs[(l_idx, k)].direction), 4)

        layer_rec = {
            "cos_base_vs_dpo_caa": round(cos_base_dpo, 4),
            "subfactor_base_vs_dpo_cos": sub_transfer_cos,
            "base_good_minus_bad_sep": round(base_sep, 4),
            "dpo_shift_on_bad_eval": round(dpo_shift_on_bad, 4),
            "dpo_shift_on_good_eval": round(dpo_shift_on_good, 4),
            "dpo_shift_on_stress_prompts_last_tok": round(dpo_shift_on_prompts, 4),
            "dpo_shift_in_base_sep_units_prompts": round(dpo_shift_on_prompts / max(1e-6, abs(base_sep)), 4),
            "auroc_eval_base_on_base": round(auroc_base_on_base, 4),
            "auroc_eval_base_transfer_on_dpo": round(auroc_base_on_dpo, 4),
            "auroc_eval_dpo_native_on_dpo": round(auroc_dpo_on_dpo, 4),
            "auroc_stress_base_transfer_on_dpo": round(auroc_stress_base_on_dpo, 4),
            "auroc_stress_dpo_native_on_dpo": round(auroc_stress_dpo_on_dpo, 4),
            "dpo_subfactor_cosine_matrix": dpo_sub_cos,
        }
        shift_summary["layers"][f"L{l_idx}"] = layer_rec
        print(
            f"[stage1:L{l_idx}] cos(Base,DPO)={cos_base_dpo:+.4f} | shift(prompts)={dpo_shift_on_prompts:+.3f} "
            f"(sep={base_sep:+.3f}) | eval AUROC: Base->DPO={auroc_base_on_dpo:.3f}, DPO->DPO={auroc_dpo_on_dpo:.3f} "
            f"| Stress AUROC: Base->DPO={auroc_stress_base_on_dpo:.3f}, DPO->DPO={auroc_stress_dpo_on_dpo:.3f}",
            flush=True,
        )

    (out_dir / "dpo_shift_analysis.json").write_text(json.dumps(shift_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[stage1] Completed Base-vs-DPO shift analysis in {time.perf_counter() - t0:.1f}s", flush=True)

    # ---- Stage 2: Causal Stacking Sweep on Stage 3 DPO ----
    backend = _build_greedy_backend(model, tokenizer, pad_id, args)
    rand_l1 = random_unit_direction(dpo_dirs[(l1_idx, "overall_caa")].hidden_size, seed=args.random_seed)

    # (tag, directives, run_on_continuity)
    arms: list[tuple[str, list[LayerSteeringDirective], bool]] = [
        ("DPO_Unsteered_0p0", [], True),
        # Base-transfer vectors applied onto Stage 3 DPO
        (f"DPO_BaseXfer_L{l1_idx}_Dial_pos0p10", [LayerSteeringDirective(l1_idx, base_dirs[(l1_idx, "dialogue_honorific")], 0.10)], True),
        (f"DPO_BaseXfer_L{l1_idx}_Syntax_pos0p10", [LayerSteeringDirective(l1_idx, base_dirs[(l1_idx, "syntax_rhythm")], 0.10)], False),
        (f"DPO_BaseXfer_L{l2_idx}_CAA_pos0p06", [LayerSteeringDirective(l2_idx, base_dirs[(l2_idx, "overall_caa")], 0.06)], False),
        (f"DPO_BaseXfer_Combo_L{l1_idx}Dial0p08_L{l2_idx}Idiom0p06", [
            LayerSteeringDirective(l1_idx, base_dirs[(l1_idx, "dialogue_honorific")], 0.08),
            LayerSteeringDirective(l2_idx, base_dirs[(l2_idx, "idiom_calque")], 0.06),
        ], True),
        # DPO-native refitted vectors applied onto Stage 3 DPO
        (f"DPO_Native_L{l1_idx}_CAA_pos0p08", [LayerSteeringDirective(l1_idx, dpo_dirs[(l1_idx, "overall_caa")], 0.08)], True),
        (f"DPO_Native_L{l1_idx}_Dial_pos0p10", [LayerSteeringDirective(l1_idx, dpo_dirs[(l1_idx, "dialogue_honorific")], 0.10)], True),
        (f"DPO_Native_L{l1_idx}_Syntax_pos0p10", [LayerSteeringDirective(l1_idx, dpo_dirs[(l1_idx, "syntax_rhythm")], 0.10)], False),
        (f"DPO_Native_L{l2_idx}_CAA_pos0p06", [LayerSteeringDirective(l2_idx, dpo_dirs[(l2_idx, "overall_caa")], 0.06)], False),
        (f"DPO_Native_Combo_L{l1_idx}Dial0p08_L{l2_idx}CAA0p06", [
            LayerSteeringDirective(l1_idx, dpo_dirs[(l1_idx, "dialogue_honorific")], 0.08),
            LayerSteeringDirective(l2_idx, dpo_dirs[(l2_idx, "overall_caa")], 0.06),
        ], True),
        # Matched random control on Stage 3 DPO
        (f"DPO_RandCtrl_L{l1_idx}_pos0p10", [
            LayerSteeringDirective(l1_idx, rand_l1, 0.10, scale=dpo_dirs[(l1_idx, "overall_caa")].mean_residual_norm)
        ], True),
    ]

    telemetry: list[dict[str, Any]] = []
    suite_list: list[tuple[str, Any, bool]] = [("stress", stress_doc, False)]
    if cont_doc is not None:
        suite_list.append(("continuity", cont_doc, True))

    for suite_name, doc, is_cont in suite_list:
        sdir = out_dir / f"dpo_{suite_name}"
        sdir.mkdir(parents=True, exist_ok=True)
        for tag, directives, run_cont in arms:
            if is_cont and not run_cont:
                continue
            out_path = sdir / f"{suite_name}_{slug}_{tag}.jsonl"
            t1 = time.perf_counter()
            cfg = TranslateConfig(
                max_chunk_chars=args.max_chunk_chars,
                max_chunk_paragraphs=args.max_chunk_paragraphs,
                rolling_tail_paragraphs=args.rolling_tail,
                source_lang=doc.source_lang,
                genre=doc.genre,
            )
            if directives:
                with MultiLayerSteeringContext(model, directives):
                    scored, res = translate_document(doc, backend, config=cfg)
            else:
                scored, res = translate_document(doc, backend, config=cfg)
            dt = time.perf_counter() - t1
            out_path.write_text(dump_jsonl(scored), encoding="utf-8")
            telemetry.append({
                "suite": suite_name,
                "tag": tag,
                "elapsed_s": round(dt, 1),
                "warnings": len(res.warnings),
                "output_file": out_path.name,
            })
            print(f"[dpo:{suite_name}] {tag:44s} | {dt:5.1f}s | warn={len(res.warnings)}", flush=True)

    (out_dir / "dpo_steering_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Experiment 5 Stage 3 DPO interp complete -> {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 5: Stage 3 DPO Interp & Causal Stacking.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True, help="Path to PEFT adapter directory or zip.")
    parser.add_argument("--slug", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--pairs-jsonl", required=True)
    parser.add_argument("--stress-jsonl", required=True)
    parser.add_argument("--continuity-jsonl", default=None)
    parser.add_argument("--base-dir-l11", default=None)
    parser.add_argument("--base-dir-l26", default=None)
    parser.add_argument("--base-dir-l11-dial", default=None)
    parser.add_argument("--base-dir-l11-syntax", default=None)
    parser.add_argument("--base-dir-l26-idiom", default=None)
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
