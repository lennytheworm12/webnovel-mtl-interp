#!/usr/bin/env python3
"""Experiment 7 (AxBench / arXiv:2505.16612): State-Dependent LoReFT vs. SAE Latent Steering vs. 20-Shot Prompting.

Subcommands (designed to run cleanly on Colab L4 or A100 with either Base or Stage 3 DPO checkpoints):
1. ``train-sae``:
   - Caches residual-stream token activations at one target layer (e.g. L11 or L26 on E4B; L9 or L36 on 12B),
     trains a Top-K SAE (AuxK dead-latent revival), ranks stiff-MTL vs. natural-prose features, and saves
     both ``sae_L{l}.pt`` and ``sae_catalog_L{l}.json``.
2. ``train-loreft``:
   - Trains multi-layer state-dependent LoReFT (e.g. ``--layers 11,26 --rank 8``) on strictly ``PROBE_TRAIN``
     matched ``(raw_ko, good_en, bad_en)`` pairs using DPO-margin + SFT NLL anchor while keeping ALL
     underlying model/adapter weights frozen.
   - Measures state-dependent selectivity (``||Δh||_stiff / ||Δh||_good``) on ``PROBE_EVAL`` and saves
     ``loreft.pt`` + ``loreft_report.json``.
3. ``eval-axbench``:
   - Apples-to-apples showdown across arbitrary ``NAME=JSONL[:rolling_tail]`` suites comparing:
     * ``Unsteered_0p0`` (optional via ``--include-unsteered``)
     * ``FewShot20_Direct`` & ``FewShot20_Contrastive`` (zero-leakage 20-shot prompting + exact token overhead)
     * ``SAE_AblateStiff`` / ``SAE_DualSteer`` / ``SAE_RandCtrl`` (residual-preserving sparse latent steering)
     * ``LoReFT`` (state-dependent low-rank representation editing, zero extra prompt tokens!)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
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


def _load_model(args: argparse.Namespace) -> tuple[Any, Any, int]:
    import torch
    import transformers
    from transformers import AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    use_bf16 = (args.precision == "bf16") or (
        args.precision == "auto" and total_vram_gb >= 36.0 and cc_major >= 8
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
    eval_bs = max(1, int(args.eval_batch_size))

    class _GreedyBackend:
        def __init__(self) -> None:
            self.total_prompt_tokens = 0
            self.total_calls = 0

        def reset_stats(self) -> None:
            self.total_prompt_tokens = 0
            self.total_calls = 0

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            prompt_text = _format_chat_prompt(tokenizer, system_prompt, user_prompt)
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=_should_add_special_tokens(prompt_text, tokenizer.bos_token),
            ).to(model.device)
            prompt_len = int(inputs["input_ids"].shape[1])
            self.total_prompt_tokens += prompt_len
            self.total_calls += 1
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
                self.total_prompt_tokens += len(ids)
                self.total_calls += 1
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
    prompts = [
        build_translation_messages(
            chunk,
            active_glossary=filter_active_glossary(doc.glossary, chunk),
            prev_summary=doc.prev_summary,
            rolling_tail=(),
            source_lang=config.source_lang,
            genre=config.genre,
        )
        for _, chunk in chunks
    ]
    raw_responses = backend.complete_batch(prompts)
    all_translations: list[str] = []
    warnings: list[str] = []
    for chunk_idx, ((_, chunk), raw_resp) in enumerate(zip(chunks, raw_responses)):
        chunk_tls, chunk_warns = parse_numbered_translation(raw_resp, len(chunk))
        for w in chunk_warns:
            warnings.append(f"Chunk {chunk_idx}: {w}")
        all_translations.extend(chunk_tls)
    updated_doc = replace(
        doc,
        segments=tuple(replace(seg, candidate=tl) for seg, tl in zip(doc.segments, all_translations)),
    )
    assert_valid_document(updated_doc)
    return updated_doc, TranslationResult(
        translations=tuple(all_translations),
        chunk_count=len(chunks),
        warnings=tuple(warnings),
    )


def _cmd_train_sae(args: argparse.Namespace) -> int:
    """Cache residual token activations at layer L and train a Top-K SAE + rank features."""
    import torch
    from webnovel_tl import (
        ContrastiveSplit,
        SAEFeatureCatalog,
        TopKSAEConfig,
        collect_top_activating_examples,
        dump_sae_catalog_json,
        extract_residual_activations,
        load_contrastive_jsonl,
        rank_translationese_features,
        save_sae_checkpoint,
        train_topk_sae,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)
    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]

    model, tokenizer, _ = _load_model(args)
    input_device = next(model.parameters()).device
    layer_idx = int(args.layer)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    def _collect_tokens(texts: Sequence[str], tag: str) -> tuple[torch.Tensor, list[tuple[str, str, str]]]:
        chunks: list[torch.Tensor] = []
        records: list[tuple[str, str, str]] = []
        for idx, text in enumerate(texts):
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length)
            ids = enc["input_ids"].to(input_device)
            mask = enc["attention_mask"].to(input_device)
            acts = extract_residual_activations(
                model, ids, attention_mask=mask, layer_indices=[layer_idx], pooling="none"
            )[layer_idx][0]  # [T, D]
            tok_ids = [int(t) for t in ids[0].cpu().tolist()]
            pieces = [tokenizer.decode([t], skip_special_tokens=False) for t in tok_ids]
            keep = [i for i, tid in enumerate(tok_ids) if tid not in special_ids]
            if not keep:
                continue
            chunks.append(acts[keep])
            for pos in keep:
                lo = max(0, pos - 5)
                hi = min(len(pieces), pos + 6)
                snip = "".join(pieces[lo:pos]) + f"[[{pieces[pos]}]]" + "".join(pieces[pos + 1 : hi])
                records.append((f"{tag}:{idx:03d}", pieces[pos], snip.replace("\n", " ")))
        return torch.cat(chunks, dim=0), records

    t0 = time.perf_counter()
    print(f"[sae:L{layer_idx}] Collecting token activations from {len(train_pairs)} matched pairs...", flush=True)
    good_acts, good_recs = _collect_tokens([p.good_en for p in train_pairs], "good")
    bad_acts, bad_recs = _collect_tokens([p.bad_en for p in train_pairs], "bad")
    all_acts = torch.cat([good_acts, bad_acts], dim=0)
    all_recs = good_recs + bad_recs
    print(
        f"[sae:L{layer_idx}] Cached {all_acts.shape[0]:,} tokens (dim={all_acts.shape[1]}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    cfg = TopKSAEConfig(
        d_in=int(all_acts.shape[1]),
        expansion_factor=int(args.expansion_factor),
        k=int(args.k),
    )
    sae, report = train_topk_sae(
        all_acts,
        cfg,
        epochs=int(args.epochs),
        batch_size=int(args.sae_batch_size),
        lr=float(args.lr),
        device="cuda",
        seed=int(args.seed),
    )
    ranked = rank_translationese_features(sae, good_acts, bad_acts, top_per_polarity=int(args.top_features))
    ex_map = collect_top_activating_examples(
        sae, all_acts, all_recs, feature_ids=[f.feature_id for f in ranked], top_n=6
    )
    enriched = tuple(replace(f, examples=ex_map.get(f.feature_id, ())) for f in ranked)
    catalog = SAEFeatureCatalog(
        model_id=args.model,
        layer_index=layer_idx,
        training=report,
        features=enriched,
    )

    ckpt_path = out_dir / f"sae_{slug}_L{layer_idx}.pt"
    cat_path = out_dir / f"sae_catalog_{slug}_L{layer_idx}.json"
    save_sae_checkpoint(sae, ckpt_path)
    cat_path.write_text(dump_sae_catalog_json(catalog), encoding="utf-8")
    print(
        f"[sae:L{layer_idx}] Done! EV={report.explained_variance:.4f} | dead={report.dead_latent_fraction:.4f} | "
        f"saved {ckpt_path.name} + {cat_path.name}",
        flush=True,
    )
    return 0


def _cmd_train_loreft(args: argparse.Namespace) -> int:
    """Train state-dependent LoReFT on PROBE_TRAIN matched pairs (DPO-margin + SFT anchor)."""
    from webnovel_tl import (
        ContrastiveSplit,
        LoReFTConfig,
        dump_loreft_report_json,
        load_contrastive_jsonl,
        resolve_text_layers_with_path,
        save_loreft_checkpoint,
        train_loreft_on_pairs,
    )
    from webnovel_tl.translate import build_translation_messages

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)
    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]
    eval_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]

    model, tokenizer, _ = _load_model(args)
    layers, _ = resolve_text_layers_with_path(model)
    text_cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(getattr(text_cfg, "hidden_size"))
    layer_indices = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip())

    def _to_tuples(ps: Sequence[Any]) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for p in ps:
            sys_p, usr_p = build_translation_messages([p.raw_ko], source_lang="ko", genre="fantasy_murim_xianxia")
            prompt_str = _format_chat_prompt(tokenizer, sys_p, usr_p)
            out.append((prompt_str, f"[1] {p.good_en.strip()}", f"[1] {p.bad_en.strip()}"))
        return out

    cfg = LoReFTConfig(
        model_id=args.model,
        layer_indices=layer_indices,
        hidden_size=hidden_size,
        rank=int(args.rank),
        dropout=float(args.dropout),
        apply_to="generation",
        init_zero_delta=True,
        label=args.label,
    )
    t0 = time.perf_counter()
    print(
        f"[loreft] Training layers={layer_indices} rank={cfg.rank} hidden={hidden_size} "
        f"on {len(train_pairs)} train / {len(eval_pairs)} eval pairs (dpo_beta={args.dpo_beta}, sft_coef={args.sft_coef})...",
        flush=True,
    )
    loreft, report = train_loreft_on_pairs(
        model,
        tokenizer,
        cfg,
        _to_tuples(train_pairs),
        eval_examples=_to_tuples(eval_pairs),
        epochs=int(args.epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        grad_accum_steps=int(args.grad_accum_steps),
        dpo_beta=float(args.dpo_beta),
        sft_coef=float(args.sft_coef),
        max_length=int(args.max_length),
        seed=int(args.seed),
    )
    ckpt_path = out_dir / f"loreft_{slug}_{args.label}.pt"
    rep_path = out_dir / f"loreft_report_{slug}_{args.label}.json"
    save_loreft_checkpoint(loreft, ckpt_path)
    rep_path.write_text(dump_loreft_report_json(report), encoding="utf-8")
    print(
        f"[loreft] Done in {time.perf_counter() - t0:.1f}s | params={report.trainable_params:,} | "
        f"loss {report.initial_loss:.4f} -> {report.final_loss:.4f} (eval={report.eval_loss}) | "
        f"delta_good={report.mean_delta_norm_good} | delta_stiff={report.mean_delta_norm_stiff} | "
        f"stiff/good ratio={report.stiff_over_good_delta_ratio}",
        flush=True,
    )
    return 0


def _cmd_eval_axbench(args: argparse.Namespace) -> int:
    """Head-to-head AxBench showdown: Unsteered vs. 20-Shot vs. SAE Latent Steering vs. LoReFT."""
    from webnovel_tl import (
        FewShotBackendAdapter,
        LoReFTContext,
        SAELatentDirective,
        SAELatentSteeringContext,
        TranslateConfig,
        dump_fewshot_pack_json,
        dump_jsonl,
        load_contrastive_jsonl,
        load_jsonl,
        load_loreft_checkpoint,
        load_sae_catalog_json,
        load_sae_checkpoint,
        select_balanced_fewshot_pack,
        select_random_sae_feature_ids,
        select_sae_feature_ids,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or _sanitize_slug(args.model)

    # Parse suites NAME=PATH[:rolling_tail]
    suites: list[tuple[str, Path, int]] = []
    all_eval_raws: list[str] = []
    loaded_docs: list[tuple[str, Any, int]] = []
    for raw in args.suite:
        name, path_spec = raw.split("=", 1)
        path_spec = path_spec.strip()
        tail_val = int(args.rolling_tail)
        if ":" in path_spec:
            head, maybe_tail = path_spec.rsplit(":", 1)
            if maybe_tail.isdigit():
                path_spec = head
                tail_val = int(maybe_tail)
        p = Path(path_spec)
        doc = load_jsonl(p.read_text(encoding="utf-8-sig"))
        all_eval_raws.extend(s.raw for s in doc.segments)
        suites.append((name.strip(), p, tail_val))
        loaded_docs.append((name.strip(), doc, tail_val))

    model, tokenizer, pad_id = _load_model(args)
    backend = _build_greedy_backend(model, tokenizer, pad_id, args)

    # Build optional 20-shot packs (strictly zero-leakage from PROBE_TRAIN!)
    fewshot_arms: list[tuple[str, Any]] = []
    if args.pairs_jsonl and args.n_shots > 0:
        pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
        for mode in ("direct", "contrastive"):
            if mode in {m.strip() for m in args.fewshot_modes.split(",") if m.strip()}:
                pack = select_balanced_fewshot_pack(
                    pairs,
                    n_shots=int(args.n_shots),
                    mode=mode,  # type: ignore[arg-type]
                    seed=int(args.seed),
                    exclude_raw_texts=all_eval_raws,
                )
                (out_dir / f"fewshot_{mode}_{args.n_shots}.json").write_text(
                    dump_fewshot_pack_json(pack), encoding="utf-8"
                )
                fewshot_arms.append((f"FewShot{args.n_shots}_{mode.capitalize()}", pack))

    # Load optional SAE checkpoints + catalogs (`LAYER=CKPT_PT:CATALOG_JSON`)
    sae_by_layer: dict[int, Any] = {}
    sae_cats: dict[int, Any] = {}
    for spec in args.sae_spec:
        l_str, rest = spec.split("=", 1)
        ckpt_s, cat_s = rest.split(":", 1)
        li = int(l_str.strip())
        sae_by_layer[li] = load_sae_checkpoint(Path(ckpt_s.strip()), device="cuda")
        sae_cats[li] = load_sae_catalog_json(Path(cat_s.strip()).read_text(encoding="utf-8-sig"))

    # Load optional LoReFT checkpoints (`LABEL=CKPT_PT`)
    loreft_models: list[tuple[str, Any]] = []
    for spec in args.loreft_ckpt:
        lbl, ckpt_s = spec.split("=", 1)
        loreft_models.append((lbl.strip(), load_loreft_checkpoint(Path(ckpt_s.strip()), device="cuda")))

    telemetry: list[dict[str, Any]] = []

    def _run_arm(suite_name: str, doc: Any, tail_val: int, arm_tag: str, active_backend: Any, ctx_mgr: Any = None) -> None:
        cfg = TranslateConfig(
            max_chunk_chars=args.max_chunk_chars,
            max_chunk_paragraphs=args.max_chunk_paragraphs,
            rolling_tail_paragraphs=tail_val,
            source_lang=doc.source_lang,
            genre=doc.genre,
        )
        backend.reset_stats()
        t0 = time.perf_counter()
        if ctx_mgr is not None:
            with ctx_mgr:
                scored, res = _translate_doc_fast(doc, active_backend, cfg)
        else:
            scored, res = _translate_doc_fast(doc, active_backend, cfg)
        dt = time.perf_counter() - t0
        out_path = out_dir / f"{suite_name}_{slug}_{arm_tag}.jsonl"
        out_path.write_text(dump_jsonl(scored), encoding="utf-8")
        row = {
            "suite": suite_name,
            "arm": arm_tag,
            "segments": len(doc.segments),
            "rolling_tail": tail_val,
            "elapsed_s": round(dt, 1),
            "warnings": len(res.warnings),
            "prompt_tokens": backend.total_prompt_tokens,
            "calls": backend.total_calls,
            "output_file": out_path.name,
        }
        telemetry.append(row)
        print(
            f"[axbench:{suite_name}] {arm_tag:32s} | {dt:5.1f}s | tok={backend.total_prompt_tokens:6d} | warn={len(res.warnings)}",
            flush=True,
        )

    for suite_name, doc, tail_val in loaded_docs:
        if args.include_unsteered:
            _run_arm(suite_name, doc, tail_val, "Unsteered_0p0", backend)

        for fs_tag, pack in fewshot_arms:
            _run_arm(suite_name, doc, tail_val, fs_tag, FewShotBackendAdapter(backend, pack))

        if sae_by_layer:
            stiff_dirs = []
            dual_dirs = []
            rand_dirs = []
            for li in sorted(sae_by_layer.keys()):
                stiff_ids = select_sae_feature_ids(sae_cats[li], polarity="stiff_mtl", top_k=int(args.sae_top_k))
                good_ids = select_sae_feature_ids(sae_cats[li], polarity="natural_prose", top_k=int(args.sae_top_k))
                rnd_ids = select_random_sae_feature_ids(
                    sae_by_layer[li].d_latent, count=len(stiff_ids), exclude_ids=(*stiff_ids, *good_ids), seed=int(args.seed) + li
                )
                if stiff_ids:
                    stiff_dirs.append(SAELatentDirective(li, stiff_ids, strength=float(args.sae_ablate_strength), mode="ablate_stiff"))
                    dual_dirs.append(SAELatentDirective(li, stiff_ids, strength=float(args.sae_ablate_strength), mode="ablate_stiff"))
                    rand_dirs.append(SAELatentDirective(li, rnd_ids, strength=float(args.sae_ablate_strength), mode="ablate_stiff"))
                if good_ids:
                    dual_dirs.append(SAELatentDirective(li, good_ids, strength=float(args.sae_boost_strength), mode="clamp_feature"))
            layer_tag = "_".join(f"L{li}" for li in sorted(sae_by_layer.keys()))
            if stiff_dirs:
                _run_arm(suite_name, doc, tail_val, f"SAE_AblateStiff_{layer_tag}", backend, SAELatentSteeringContext(model, sae_by_layer, stiff_dirs))
            if dual_dirs:
                _run_arm(suite_name, doc, tail_val, f"SAE_DualSteer_{layer_tag}", backend, SAELatentSteeringContext(model, sae_by_layer, dual_dirs))
            if rand_dirs:
                _run_arm(suite_name, doc, tail_val, f"SAE_RandCtrl_{layer_tag}", backend, SAELatentSteeringContext(model, sae_by_layer, rand_dirs))

        for lbl, lmod in loreft_models:
            _run_arm(suite_name, doc, tail_val, f"LoReFT_{lbl}", backend, LoReFTContext(model, lmod, apply_to="generation"))

    (out_dir / "axbench_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 7: LoReFT vs. SAE Latent Steering vs. 20-Shot Prompting.")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=True)
        p.add_argument("--adapter", default=None, help="Optional Stage 3 DPO PEFT adapter zip/dir.")
        p.add_argument("--slug", default=None)
        p.add_argument("--revision", default=None)
        p.add_argument("--trust-remote-code", action="store_true")
        p.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto")
        p.add_argument("--merge-adapter", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--output-dir", required=True)

    p1 = sub.add_parser("train-sae", help="Cache residual activations at layer L and train Top-K SAE.")
    _add_common(p1)
    p1.add_argument("--pairs-jsonl", required=True)
    p1.add_argument("--layer", type=int, required=True)
    p1.add_argument("--expansion-factor", type=int, default=4)
    p1.add_argument("--k", type=int, default=32)
    p1.add_argument("--epochs", type=int, default=12)
    p1.add_argument("--sae-batch-size", type=int, default=512)
    p1.add_argument("--lr", type=float, default=5e-4)
    p1.add_argument("--max-length", type=int, default=256)
    p1.add_argument("--top-features", type=int, default=20)

    p2 = sub.add_parser("train-loreft", help="Train state-dependent LoReFT on PROBE_TRAIN matched pairs.")
    _add_common(p2)
    p2.add_argument("--pairs-jsonl", required=True)
    p2.add_argument("--layers", required=True, help="Comma-separated layer indices, e.g. 11,26")
    p2.add_argument("--rank", type=int, default=8)
    p2.add_argument("--dropout", type=float, default=0.05)
    p2.add_argument("--epochs", type=int, default=4)
    p2.add_argument("--lr", type=float, default=2e-4)
    p2.add_argument("--weight-decay", type=float, default=1e-2)
    p2.add_argument("--grad-accum-steps", type=int, default=4)
    p2.add_argument("--dpo-beta", type=float, default=0.1)
    p2.add_argument("--sft-coef", type=float, default=0.25)
    p2.add_argument("--max-length", type=int, default=512)
    p2.add_argument("--label", default="r8_dpo_sft")

    p3 = sub.add_parser("eval-axbench", help="Evaluate Unsteered vs. 20-Shot vs. SAE Steering vs. LoReFT.")
    _add_common(p3)
    p3.add_argument("--suite", action="append", required=True, help="NAME=PATH[:rolling_tail]")
    p3.add_argument("--pairs-jsonl", default=None, help="Contrastive pairs JSONL for 20-shot packs.")
    p3.add_argument("--n-shots", type=int, default=20)
    p3.add_argument("--fewshot-modes", default="direct,contrastive")
    p3.add_argument("--sae-spec", action="append", default=[], help="LAYER=CKPT_PT:CATALOG_JSON (repeatable)")
    p3.add_argument("--sae-top-k", type=int, default=12)
    p3.add_argument("--sae-ablate-strength", type=float, default=1.0)
    p3.add_argument("--sae-boost-strength", type=float, default=1.5)
    p3.add_argument("--loreft-ckpt", action="append", default=[], help="LABEL=CKPT_PT (repeatable)")
    p3.add_argument("--include-unsteered", action="store_true")
    p3.add_argument("--rolling-tail", type=int, default=3)
    p3.add_argument("--max-chunk-paragraphs", type=int, default=8)
    p3.add_argument("--max-chunk-chars", type=int, default=1200)
    p3.add_argument("--eval-batch-size", type=int, default=8)
    p3.add_argument("--max-new-tokens", type=int, default=1024)
    p3.add_argument("--repetition-penalty", type=float, default=1.08)

    args = parser.parse_args(argv)
    _bootstrap_environment()
    if args.command == "train-sae":
        return _cmd_train_sae(args)
    if args.command == "train-loreft":
        return _cmd_train_loreft(args)
    if args.command == "eval-axbench":
        return _cmd_eval_axbench(args)
    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
