#!/usr/bin/env python3
"""Critic-proof Stage 3 DPO Mechanistic Interp & Anti-Overfitting 5-Suite Protocol (E4B & 12B).

Subcommands (each bounded < 25 min on Colab L4 to stay safely inside proxy limits):
1. ``subspace-shift``:
   - Sweeps ALL layers ``0..L-1`` toggling ``disable_adapter()`` vs. adapter-enabled.
   - Projects ``Δh_dpo = mean(h_dpo) - mean(h_base)`` onto ``overall_caa``, ``idiom_calque``,
     ``dialogue_honorific``, and ``syntax_rhythm`` at EVERY layer (both contrastive eval &
     Stress prompts), and computes ``cos(v_base, v_dpo)`` at every layer.
   - Auto-selects early-mid peak lobe ``L1`` and upper-mid peak lobe ``L2``, fits DPO-native
     sub-factor directions AND Gram-Schmidt orthogonalized ``v_{idiom ⊥ dial}`` / ``v_{caa ⊥ dial}``.
2. ``dev-gs-sweep``:
   - Runs a tight dev sweep on ``Stress (24) + Continuity (48)`` testing DPO-native single-layer
     and Gram-Schmidt orthogonalized split-layer combos (``L1 Dial + L2 Idiom⊥Dial``,
     ``L1 Dial + L2 CAA⊥Dial``) + matched random control.
3. ``eval-5suite``:
   - Anti-overfitting gate: takes ONE frozen recipe JSON (chosen strictly on Stress+Continuity dev)
     and evaluates that exact frozen config + an equal-norm matched random control across ALL
     remaining held-out OOD suites (``ood_idiom_holdout``, ``ood_aihub_drama_test``,
     ``ood_wmt24pp_literary`` — or all 5 suites = 438 segments).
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
        dest = Path(f"/content/active_adapter_{p.stem}")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(dest)
        if (dest / "adapter_config.json").is_file():
            return dest
        for sub in dest.rglob("adapter_config.json"):
            return sub.parent
        raise FileNotFoundError(f"adapter_config.json not found inside {p}")
    raise FileNotFoundError(f"Adapter path not found: {p}")


def _load_model_with_adapter(
    args: argparse.Namespace,
    *,
    allow_merge: bool = False,
) -> tuple[Any, Any, int]:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    req_prec = getattr(args, "precision", "auto")
    use_full_bf16 = (req_prec == "bf16") or (req_prec == "auto" and total_vram_gb >= 36.0 and cc_major >= 8)

    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = _normalize_token_ids(tokenizer.eos_token_id)[0]

    if use_full_bf16:
        print(f"[model] Loading {args.model} in native bf16 on {total_vram_gb:.1f}GB GPU...", flush=True)
        base_model = None
        last_err: Exception | None = None
        for loader_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            loader_cls = getattr(transformers, loader_name, None)
            if loader_cls is None:
                continue
            try:
                base_model = loader_cls.from_pretrained(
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
        if base_model is None:
            raise last_err or RuntimeError(f"Could not load {args.model} in bf16")
    else:
        print(f"[model] Loading {args.model} in 4-bit NF4 on {total_vram_gb:.1f}GB GPU...", flush=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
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
    if allow_merge and use_full_bf16 and getattr(args, "merge_adapter", True):
        print("[adapter] Merging LoRA adapter into bf16 base weights (merge_and_unload)...", flush=True)
        model = model.merge_and_unload()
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
    eval_bs = max(1, int(getattr(args, "eval_batch_size", 8)))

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

        def complete_batch(self, prompts: Sequence[tuple[str, str]]) -> list[str]:
            if eval_bs <= 1 or len(prompts) <= 1:
                return [self.complete(sys_p, usr_p) for sys_p, usr_p in prompts]
            encoded: list[list[int]] = []
            for sys_p, usr_p in prompts:
                prompt_text = _format_chat_prompt(tokenizer, sys_p, usr_p)
                ids = tokenizer(
                    prompt_text,
                    add_special_tokens=_should_add_special_tokens(prompt_text, tokenizer.bos_token),
                )["input_ids"]
                encoded.append(list(ids))
            order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
            outputs = [""] * len(prompts)
            cur_bs = eval_bs
            pos = 0
            while pos < len(order):
                batch_idx = order[pos : pos + cur_bs]
                seqs = [encoded[i] for i in batch_idx]
                max_len = max(len(s) for s in seqs)
                padded = [[pad_id] * (max_len - len(s)) + s for s in seqs]
                masks = [[0] * (max_len - len(s)) + [1] * len(s) for s in seqs]
                batch_in = {
                    "input_ids": torch.tensor(padded, device=model.device, dtype=torch.long),
                    "attention_mask": torch.tensor(masks, device=model.device, dtype=torch.long),
                }
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": args.max_new_tokens,
                    "repetition_penalty": args.repetition_penalty,
                    "pad_token_id": pad_id,
                    "do_sample": False,
                }
                if eos_stop is not None:
                    gen_kwargs["eos_token_id"] = eos_stop
                try:
                    with torch.no_grad():
                        out_ids = model.generate(**batch_in, **gen_kwargs)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower() or cur_bs <= 1:
                        raise
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                for r_i, orig_i in enumerate(batch_idx):
                    outputs[orig_i] = tokenizer.decode(out_ids[r_i][max_len:], skip_special_tokens=True)
                pos += len(batch_idx)
            return outputs

    return _GreedyBackend()


def _translate_doc_fast(doc: Any, backend: Any, config: Any) -> tuple[Any, Any]:
    """Use batched decoding for rolling_tail=0 suites; exact translate_document otherwise."""
    from dataclasses import replace
    from webnovel_tl import TranslationResult, assert_valid_document, translate_document
    from webnovel_tl.translate import (
        build_translation_messages,
        chunk_paragraphs,
        filter_active_glossary,
        parse_numbered_translation,
    )

    if config.rolling_tail_paragraphs > 0 or not hasattr(backend, "complete_batch"):
        return translate_document(doc, backend, config=config)

    assert_valid_document(doc)
    paragraphs = [seg.raw for seg in doc.segments]
    chunks = chunk_paragraphs(
        paragraphs,
        max_chars=config.max_chunk_chars,
        max_paragraphs=config.max_chunk_paragraphs,
    )
    prompts: list[tuple[str, str]] = []
    for _, chunk in chunks:
        active_glossary = filter_active_glossary(doc.glossary, chunk)
        prompts.append(
            build_translation_messages(
                chunk,
                active_glossary=active_glossary,
                prev_summary=doc.prev_summary,
                rolling_tail=(),
                source_lang=config.source_lang,
                genre=config.genre,
            )
        )
    raw_responses = backend.complete_batch(prompts)
    all_translations: list[str] = []
    warnings: list[str] = []
    for chunk_idx, ((_, chunk), raw_resp) in enumerate(zip(chunks, raw_responses)):
        chunk_tls, chunk_warns = parse_numbered_translation(raw_resp, len(chunk))
        for w in chunk_warns:
            warnings.append(f"Chunk {chunk_idx}: {w}")
        all_translations.extend(chunk_tls)
    updated_segments = tuple(
        replace(seg, candidate=tl) for seg, tl in zip(doc.segments, all_translations)
    )
    updated_doc = replace(doc, segments=updated_segments)
    assert_valid_document(updated_doc)
    return updated_doc, TranslationResult(
        translations=tuple(all_translations),
        chunk_count=len(chunks),
        warnings=tuple(warnings),
    )


def _extract_all_layer_vectors(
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


def _mean_vec(vecs: Sequence[Sequence[float]]) -> list[float]:
    n = len(vecs)
    d = len(vecs[0])
    acc = [0.0] * d
    for v in vecs:
        for i in range(d):
            acc[i] += float(v[i])
    return [x / n for x in acc]


def _vec_sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [float(x) - float(y) for x, y in zip(a, b)]


def _cmd_subspace_shift(args: argparse.Namespace) -> int:
    """Measure full 0..L-1 Δh_dpo shift onto overall/idiom/dialogue/syntax + cos(v_base, v_dpo)."""
    from webnovel_tl import (
        ContrastiveSplit,
        SubFactor,
        compute_auroc,
        compute_cosine_matrix,
        dump_direction_json,
        fit_caa_direction,
        load_contrastive_jsonl,
        load_jsonl,
        orthogonalize_direction,
        resolve_text_layers_with_path,
    )
    from webnovel_tl.translate import build_translation_messages

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)

    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]
    eval_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]
    stress_doc = load_jsonl(Path(args.stress_jsonl).read_text(encoding="utf-8-sig"))

    tr_bad = [p.bad_en for p in train_pairs]
    tr_good = [p.good_en for p in train_pairs]
    ev_bad = [p.bad_en for p in eval_pairs]
    ev_good = [p.good_en for p in eval_pairs]
    st_bad = [s.mtl for s in stress_doc.segments if s.mtl]
    st_good = [s.human for s in stress_doc.segments if s.human]
    ev_labels = [0] * len(ev_bad) + [1] * len(ev_good)
    st_labels = [0] * len(st_bad) + [1] * len(st_good)

    sf_indices = {
        sf.value: [i for i, p in enumerate(train_pairs) if p.sub_factor == sf]
        for sf in (SubFactor.IDIOM_CALQUE, SubFactor.DIALOGUE_HONORIFIC, SubFactor.SYNTAX_RHYTHM)
    }

    model, tokenizer, _ = _load_model_with_adapter(args)
    layers_mod, layers_path = resolve_text_layers_with_path(model)
    n_layers = len(layers_mod)
    all_layers = list(range(n_layers))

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

    t0 = time.perf_counter()
    print(f"[shift] Sweeping ALL {n_layers} layers on Base (adapter disabled)...", flush=True)
    with model.disable_adapter():
        b_tr_bad = _extract_all_layer_vectors(model, tokenizer, tr_bad, all_layers, batch_size=args.batch_size)
        b_tr_good = _extract_all_layer_vectors(model, tokenizer, tr_good, all_layers, batch_size=args.batch_size)
        b_ev_bad = _extract_all_layer_vectors(model, tokenizer, ev_bad, all_layers, batch_size=args.batch_size)
        b_ev_good = _extract_all_layer_vectors(model, tokenizer, ev_good, all_layers, batch_size=args.batch_size)
        b_st_bad = _extract_all_layer_vectors(model, tokenizer, st_bad, all_layers, batch_size=args.batch_size)
        b_st_good = _extract_all_layer_vectors(model, tokenizer, st_good, all_layers, batch_size=args.batch_size)
        b_prompts = _extract_all_layer_vectors(
            model, tokenizer, stress_prompts, all_layers, pooling="last", batch_size=4, max_length=768
        )

    print(f"[shift] Sweeping ALL {n_layers} layers on Stage 3 DPO (adapter enabled)...", flush=True)
    d_tr_bad = _extract_all_layer_vectors(model, tokenizer, tr_bad, all_layers, batch_size=args.batch_size)
    d_tr_good = _extract_all_layer_vectors(model, tokenizer, tr_good, all_layers, batch_size=args.batch_size)
    d_ev_bad = _extract_all_layer_vectors(model, tokenizer, ev_bad, all_layers, batch_size=args.batch_size)
    d_ev_good = _extract_all_layer_vectors(model, tokenizer, ev_good, all_layers, batch_size=args.batch_size)
    d_st_bad = _extract_all_layer_vectors(model, tokenizer, st_bad, all_layers, batch_size=args.batch_size)
    d_st_good = _extract_all_layer_vectors(model, tokenizer, st_good, all_layers, batch_size=args.batch_size)
    d_prompts = _extract_all_layer_vectors(
        model, tokenizer, stress_prompts, all_layers, pooling="last", batch_size=4, max_length=768
    )

    layer_rows: list[dict[str, Any]] = []
    base_arts: dict[tuple[int, str], Any] = {}
    dpo_arts: dict[tuple[int, str], Any] = {}

    for li in all_layers:
        b_ov, _ = fit_caa_direction(b_tr_good[li], b_tr_bad[li], model_id=args.model, layer_index=li, label="overall_caa")
        d_ov, _ = fit_caa_direction(d_tr_good[li], d_tr_bad[li], model_id=f"{args.model}+dpo", layer_index=li, label="dpo_overall_caa")
        base_arts[(li, "overall_caa")] = b_ov
        dpo_arts[(li, "overall_caa")] = d_ov

        for sf_name, idxs in sf_indices.items():
            b_sf, _ = fit_caa_direction(
                [b_tr_good[li][i] for i in idxs], [b_tr_bad[li][i] for i in idxs],
                model_id=args.model, layer_index=li, label=sf_name,
            )
            d_sf, _ = fit_caa_direction(
                [d_tr_good[li][i] for i in idxs], [d_tr_bad[li][i] for i in idxs],
                model_id=f"{args.model}+dpo", layer_index=li, label=f"dpo_{sf_name}",
            )
            base_arts[(li, sf_name)] = b_sf
            dpo_arts[(li, sf_name)] = d_sf

        # Mean residual shift vectors Δh_dpo = mean(h_dpo) - mean(h_base)
        dh_prompt = _vec_sub(_mean_vec(d_prompts[li]), _mean_vec(b_prompts[li]))
        dh_eval_bad = _vec_sub(_mean_vec(d_ev_bad[li]), _mean_vec(b_ev_bad[li]))
        dh_eval_good = _vec_sub(_mean_vec(d_ev_good[li]), _mean_vec(b_ev_good[li]))
        base_sep_ov = _dot(_vec_sub(_mean_vec(b_ev_good[li]), _mean_vec(b_ev_bad[li])), b_ov.direction)

        # AUROC on DPO activations (Base-transfer vs DPO-native)
        ev_auc_base = compute_auroc(ev_labels, [_dot(v, b_ov.direction) for v in b_ev_bad[li]] + [_dot(v, b_ov.direction) for v in b_ev_good[li]])
        st_auc_base = compute_auroc(st_labels, [_dot(v, b_ov.direction) for v in b_st_bad[li]] + [_dot(v, b_ov.direction) for v in b_st_good[li]])
        ev_auc_dpo = compute_auroc(ev_labels, [_dot(v, d_ov.direction) for v in d_ev_bad[li]] + [_dot(v, d_ov.direction) for v in d_ev_good[li]])
        st_auc_dpo = compute_auroc(st_labels, [_dot(v, d_ov.direction) for v in d_st_bad[li]] + [_dot(v, d_ov.direction) for v in d_st_good[li]])

        row = {
            "layer": li,
            "depth_frac": round(li / max(1, n_layers - 1), 4),
            "base_eval_auroc": round(ev_auc_base, 4),
            "base_stress_auroc": round(st_auc_base, 4),
            "dpo_eval_auroc": round(ev_auc_dpo, 4),
            "dpo_stress_auroc": round(st_auc_dpo, 4),
            "select_score": round(0.5 * (ev_auc_dpo + st_auc_dpo), 4),
            "cos_base_dpo": {
                k: round(_dot(base_arts[(li, k)].direction, dpo_arts[(li, k)].direction), 4)
                for k in ("overall_caa", "idiom_calque", "dialogue_honorific", "syntax_rhythm")
            },
            "base_good_minus_bad_sep": round(base_sep_ov, 4),
            "dh_prompt_proj": {
                k: round(_dot(dh_prompt, base_arts[(li, k)].direction), 4)
                for k in ("overall_caa", "idiom_calque", "dialogue_honorific", "syntax_rhythm")
            },
            "dh_eval_bad_proj": {
                k: round(_dot(dh_eval_bad, base_arts[(li, k)].direction), 4)
                for k in ("overall_caa", "idiom_calque", "dialogue_honorific", "syntax_rhythm")
            },
            "dh_eval_good_proj": {
                k: round(_dot(dh_eval_good, base_arts[(li, k)].direction), 4)
                for k in ("overall_caa", "idiom_calque", "dialogue_honorific", "syntax_rhythm")
            },
            "dpo_cos_idiom_dial": round(
                _dot(dpo_arts[(li, "idiom_calque")].direction, dpo_arts[(li, "dialogue_honorific")].direction), 4
            ),
        }
        layer_rows.append(row)

    # Pick L1 (early-mid lobe: 15%-45%) and L2 (upper-mid lobe: 50%-78%)
    lo1, hi1 = max(2, int(n_layers * 0.15)), min(n_layers - 2, int(n_layers * 0.45))
    lo2, hi2 = max(hi1 + 1, int(n_layers * 0.50)), min(n_layers - 2, int(n_layers * 0.78))
    l1_idx = args.force_l1 if args.force_l1 is not None else max(range(lo1, hi1 + 1), key=lambda i: layer_rows[i]["select_score"])
    l2_idx = args.force_l2 if args.force_l2 is not None else max(range(lo2, hi2 + 1), key=lambda i: layer_rows[i]["select_score"])

    # Dump DPO-native + Base + Gram-Schmidt orthogonalized directions at L1 and L2!
    dirs_out = out_dir / "directions"
    dirs_out.mkdir(parents=True, exist_ok=True)
    for li in (l1_idx, l2_idx):
        for k in ("overall_caa", "idiom_calque", "dialogue_honorific", "syntax_rhythm"):
            (dirs_out / f"base_L{li}_{k}.json").write_text(dump_direction_json(base_arts[(li, k)]), encoding="utf-8")
            (dirs_out / f"dpo_L{li}_{k}.json").write_text(dump_direction_json(dpo_arts[(li, k)]), encoding="utf-8")
        # Gram-Schmidt orthogonalized directions against dialogue_honorific!
        gs_idiom = orthogonalize_direction(dpo_arts[(li, "idiom_calque")], dpo_arts[(li, "dialogue_honorific")], label=f"dpo_L{li}_idiom_perp_dial")
        gs_caa = orthogonalize_direction(dpo_arts[(li, "overall_caa")], dpo_arts[(li, "dialogue_honorific")], label=f"dpo_L{li}_caa_perp_dial")
        (dirs_out / f"dpo_L{li}_idiom_perp_dial.json").write_text(dump_direction_json(gs_idiom), encoding="utf-8")
        (dirs_out / f"dpo_L{li}_caa_perp_dial.json").write_text(dump_direction_json(gs_caa), encoding="utf-8")

    report = {
        "type": "dpo_subspace_shift_report",
        "model": args.model,
        "slug": slug,
        "layers_path": layers_path,
        "num_layers": n_layers,
        "l1_idx": l1_idx,
        "l2_idx": l2_idx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "subfactor_cosine_dpo_L1": compute_cosine_matrix({k: dpo_arts[(l1_idx, k)].direction for k in ("overall_caa", "idiom_calque", "dialogue_honorific", "syntax_rhythm")}),
        "subfactor_cosine_dpo_L2": compute_cosine_matrix({k: dpo_arts[(l2_idx, k)].direction for k in ("overall_caa", "idiom_calque", "dialogue_honorific", "syntax_rhythm")}),
        "layers": layer_rows,
    }
    (out_dir / f"subspace_shift_{slug}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for li, tag in ((l1_idx, "L1"), (l2_idx, "L2")):
        r = layer_rows[li]
        print(
            f"[shift:{tag}=L{li}] dpo_auc(ev/st)={r['dpo_eval_auroc']}/{r['dpo_stress_auroc']} | "
            f"cos(Base,DPO)={r['cos_base_dpo']} | dh_prompt={r['dh_prompt_proj']} | "
            f"dpo_cos(idiom,dial)={r['dpo_cos_idiom_dial']:+.3f}",
            flush=True,
        )
    print(f"[shift] Done in {report['elapsed_s']}s -> {out_dir / f'subspace_shift_{slug}.json'}", flush=True)
    return 0


def _cmd_dev_gs_sweep(args: argparse.Namespace) -> int:
    """Run compact Gram-Schmidt orthogonalized dev sweep on Stress (24) + Continuity (48)."""
    from webnovel_tl import (
        LayerSteeringDirective,
        MultiLayerSteeringContext,
        TranslateConfig,
        dump_jsonl,
        load_direction_json,
        load_jsonl,
        random_unit_direction,
        translate_document,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)
    shift_meta = json.loads(Path(args.shift_json).read_text(encoding="utf-8"))
    l1 = int(shift_meta["l1_idx"])
    l2 = int(shift_meta["l2_idx"])
    ddir = Path(args.directions_dir)

    def _ld(name: str) -> Any:
        return load_direction_json((ddir / name).read_text(encoding="utf-8"))

    d1_caa = _ld(f"dpo_L{l1}_overall_caa.json")
    d1_dial = _ld(f"dpo_L{l1}_dialogue_honorific.json")
    d1_syn = _ld(f"dpo_L{l1}_syntax_rhythm.json")
    d2_caa = _ld(f"dpo_L{l2}_overall_caa.json")
    d2_idiom_gs = _ld(f"dpo_L{l2}_idiom_perp_dial.json")
    d2_caa_gs = _ld(f"dpo_L{l2}_caa_perp_dial.json")

    model, tokenizer, pad_id = _load_model_with_adapter(args, allow_merge=True)
    backend = _build_greedy_backend(model, tokenizer, pad_id, args)
    rand_l1 = random_unit_direction(d1_caa.hidden_size, seed=args.random_seed)

    stress_doc = load_jsonl(Path(args.stress_jsonl).read_text(encoding="utf-8-sig"))
    cont_doc = load_jsonl(Path(args.continuity_jsonl).read_text(encoding="utf-8-sig"))

    a1 = float(args.alpha_l1)
    a1_hi = round(a1 * 1.4, 4)
    a2 = float(args.alpha_l2)
    def _atag(v: float) -> str:
        return f"{v:.3f}".rstrip("0").rstrip(".").replace(".", "p")

    # Tight calibrated dev sweep (all DPO-native, safe L2 norm scaling!)
    arms: list[tuple[str, list[LayerSteeringDirective], bool]] = [
        ("DPO_Unsteered_0p0", [], True),
        (f"DPO_L{l1}_Dial_pos{_atag(a1)}", [LayerSteeringDirective(l1, d1_dial, a1)], True),
        (f"DPO_L{l1}_Dial_pos{_atag(a1_hi)}", [LayerSteeringDirective(l1, d1_dial, a1_hi)], True),
        (f"DPO_L{l1}_CAA_pos{_atag(a1)}", [LayerSteeringDirective(l1, d1_caa, a1)], True),
        (f"DPO_GS_L{l1}Dial{_atag(a1)}_L{l2}CAAPerp{_atag(a2)}", [
            LayerSteeringDirective(l1, d1_dial, a1),
            LayerSteeringDirective(l2, d2_caa_gs, a2),
        ], True),
        (f"DPO_RandCtrl_L{l1}p{_atag(a1)}", [
            LayerSteeringDirective(l1, rand_l1, a1, scale=d1_caa.mean_residual_norm),
        ], True),
    ]

    wanted = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    telemetry: list[dict[str, Any]] = []
    for suite_name, doc, is_cont in (("stress", stress_doc, False), ("continuity", cont_doc, True)):
        if suite_name not in wanted:
            continue
        sdir = out_dir / f"dev_{suite_name}"
        sdir.mkdir(parents=True, exist_ok=True)
        for tag, directives, run_cont in arms:
            if is_cont and not run_cont:
                continue
            out_path = sdir / f"{suite_name}_{slug}_{tag}.jsonl"
            t0 = time.perf_counter()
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
            dt = time.perf_counter() - t0
            out_path.write_text(dump_jsonl(scored), encoding="utf-8")
            telemetry.append({"suite": suite_name, "tag": tag, "elapsed_s": round(dt, 1), "warnings": len(res.warnings), "output_file": out_path.name})
            print(f"[dev:{suite_name}] {tag:40s} | {dt:5.1f}s | warn={len(res.warnings)}", flush=True)
    (out_dir / "dev_gs_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_eval_5suite(args: argparse.Namespace) -> int:
    """Anti-overfitting gate: run ONE frozen recipe + equal-norm Random Control across held-out suites."""
    from webnovel_tl import (
        LayerSteeringDirective,
        MultiLayerSteeringContext,
        TranslateConfig,
        dump_jsonl,
        load_direction_json,
        load_jsonl,
        random_unit_direction,
        translate_document,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)
    recipe = json.loads(Path(args.recipe_json).read_text(encoding="utf-8"))
    recipe_name = str(recipe["name"])

    directives: list[LayerSteeringDirective] = []
    rand_directives: list[LayerSteeringDirective] = []
    for i, item in enumerate(recipe["directives"]):
        art = load_direction_json(Path(item["direction_json"]).read_text(encoding="utf-8"))
        alpha = float(item["alpha"])
        layer = int(item["layer"])
        directives.append(LayerSteeringDirective(layer, art, alpha))
        rvec = random_unit_direction(art.hidden_size, seed=args.random_seed + i)
        rand_directives.append(LayerSteeringDirective(layer, rvec, alpha, scale=art.mean_residual_norm))

    model, tokenizer, pad_id = _load_model_with_adapter(args, allow_merge=True)
    backend = _build_greedy_backend(model, tokenizer, pad_id, args)

    # Parse NAME=PATH[:rolling_tail] suite specs
    suites: list[tuple[str, Path, int]] = []
    for raw in args.suite:
        name, path_spec = raw.split("=", 1)
        path_spec = path_spec.strip()
        tail_val = int(args.rolling_tail)
        if ":" in path_spec:
            head, maybe_tail = path_spec.rsplit(":", 1)
            if maybe_tail.isdigit():
                path_spec = head
                tail_val = int(maybe_tail)
        suites.append((name.strip(), Path(path_spec), tail_val))

    telemetry: list[dict[str, Any]] = []
    arms = [(recipe_name, directives), (f"RandCtrl_{recipe_name}", rand_directives)]
    if args.include_unsteered:
        arms.insert(0, ("Unsteered_0p0", []))

    for suite_name, suite_path, suite_tail in suites:
        doc = load_jsonl(suite_path.read_text(encoding="utf-8-sig"))
        for arm_tag, dirs in arms:
            out_path = out_dir / f"{suite_name}_{slug}_{arm_tag}.jsonl"
            t0 = time.perf_counter()
            cfg = TranslateConfig(
                max_chunk_chars=args.max_chunk_chars,
                max_chunk_paragraphs=args.max_chunk_paragraphs,
                rolling_tail_paragraphs=suite_tail,
                source_lang=doc.source_lang,
                genre=doc.genre,
            )
            if dirs:
                with MultiLayerSteeringContext(model, dirs):
                    scored, res = _translate_doc_fast(doc, backend, cfg)
            else:
                scored, res = _translate_doc_fast(doc, backend, cfg)
            dt = time.perf_counter() - t0
            out_path.write_text(dump_jsonl(scored), encoding="utf-8")
            telemetry.append({"suite": suite_name, "arm": arm_tag, "rolling_tail": suite_tail, "segments": len(doc.segments), "elapsed_s": round(dt, 1), "warnings": len(res.warnings), "output_file": out_path.name})
            print(f"[5suite:{suite_name}] {arm_tag:36s} | {len(doc.segments):3d} segs | tail={suite_tail} | {dt:5.1f}s | warn={len(res.warnings)}", flush=True)

    (out_dir / "eval_5suite_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 DPO Subspace Shift, Gram-Schmidt Dev & 5-Suite Gate.")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=True)
        p.add_argument("--adapter", required=True)
        p.add_argument("--slug", default=None)
        p.add_argument("--revision", default=None)
        p.add_argument("--trust-remote-code", action="store_true")
        p.add_argument("--random-seed", type=int, default=42)
        p.add_argument("--rolling-tail", type=int, default=3)
        p.add_argument("--max-chunk-paragraphs", type=int, default=8)
        p.add_argument("--max-chunk-chars", type=int, default=1200)
        p.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto")
        p.add_argument("--merge-adapter", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--eval-batch-size", type=int, default=8)
        p.add_argument("--max-new-tokens", type=int, default=1024)
        p.add_argument("--repetition-penalty", type=float, default=1.08)
        p.add_argument("--output-dir", required=True)

    p1 = sub.add_parser("subspace-shift", help="Full 0..L-1 Δh_dpo projection & cos(v_base, v_dpo) sweep.")
    _add_common(p1)
    p1.add_argument("--pairs-jsonl", required=True)
    p1.add_argument("--stress-jsonl", required=True)
    p1.add_argument("--batch-size", type=int, default=8)
    p1.add_argument("--force-l1", type=int, default=None)
    p1.add_argument("--force-l2", type=int, default=None)

    p2 = sub.add_parser("dev-gs-sweep", help="Gram-Schmidt orthogonalized dev sweep on Stress + Continuity.")
    _add_common(p2)
    p2.add_argument("--shift-json", required=True)
    p2.add_argument("--directions-dir", required=True)
    p2.add_argument("--stress-jsonl", required=True)
    p2.add_argument("--continuity-jsonl", required=True)
    p2.add_argument("--alpha-l1", type=float, default=0.06)
    p2.add_argument("--alpha-l2", type=float, default=0.04)
    p2.add_argument("--suites", default="stress,continuity")

    p3 = sub.add_parser("eval-5suite", help="Anti-overfitting gate: frozen recipe + random ctrl on held-out suites.")
    _add_common(p3)
    p3.add_argument("--recipe-json", required=True)
    p3.add_argument("--suite", action="append", required=True, help="NAME=JSONL_PATH (repeatable)")
    p3.add_argument("--include-unsteered", action="store_true")

    args = parser.parse_args(argv)
    _bootstrap_environment()
    if args.command == "subspace-shift":
        return _cmd_subspace_shift(args)
    if args.command == "dev-gs-sweep":
        return _cmd_dev_gs_sweep(args)
    if args.command == "eval-5suite":
        return _cmd_eval_5suite(args)
    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
