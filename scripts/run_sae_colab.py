#!/usr/bin/env python3
"""Colab GPU runner for Step 5: Tiny Top-K Sparse Autoencoder (SAE) on target layer l*.

Workflow:
1. Extracts token-level residual activations at ``--layer`` across English rough-MTL and
   natural-prose corpus texts (capped at ``--max-tokens``, default 150,000), saving a
   reusable fp16/bf16 activation cache if requested.
2. Trains ``TopKSAE(d_in -> expansion_factor * d_in, k=32)`` with AuxK dead-latent revival.
3. Ranks monosemantic ``stiff_mtl`` vs ``natural_prose`` latents on ``probe_eval`` pairs
   and collects top-activating context snippets into a verified ``SAEFeatureCatalog`` JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

COLAB_REPO_DIR = Path("/content/webnovel-tl")
for _cand_dir in (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "scripts",
    COLAB_REPO_DIR / "scripts",
):
    if (_cand_dir / "colab_model_utils.py").is_file() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from run_interp_colab import (  # noqa: E402
    _bootstrap_environment,
    _load_model_and_tokenizer,
    _sanitize_slug,
)


def make_token_snippet(text: str, char_start: int, char_end: int, radius: int = 45) -> str:
    """Build a compact context snippet highlighting the activating token with ``[[...]]``."""
    lo = max(0, char_start - radius)
    hi = min(len(text), char_end + radius)
    prefix = "..." if lo > 0 else ""
    suffix = "..." if hi < len(text) else ""
    return (
        f"{prefix}{text[lo:char_start]}[[{text[char_start:char_end]}]]"
        f"{text[char_end:hi]}{suffix}"
    )


def _extract_token_bank(
    model: Any,
    tokenizer: Any,
    docs: Sequence[tuple[str, str]],
    *,
    layer_index: int,
    max_tokens: int,
    max_seq_len: int = 256,
) -> tuple[Any, list[tuple[str, str, str]]]:
    """Capture per-token activations and context snippets up to ``max_tokens``."""
    import torch
    from webnovel_tl.interp import extract_residual_activations, resolve_text_layers_with_path

    layers, _ = resolve_text_layers_with_path(model)
    device = getattr(model, "device", None) or next(layers[0].parameters()).device
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    act_chunks: list[torch.Tensor] = []
    records: list[tuple[str, str, str]] = []
    total = 0

    for doc_id, text in docs:
        if total >= max_tokens:
            break
        clean = text.strip()
        if not clean:
            continue
        offsets: list[tuple[int, int]] | None = None
        try:
            enc = tokenizer(
                clean,
                truncation=True,
                max_length=max_seq_len,
                return_tensors="pt",
                return_offsets_mapping=True,
            )
            raw_off = enc.pop("offset_mapping", None)
            if raw_off is not None:
                offsets = [(int(s), int(e)) for s, e in raw_off[0].tolist()]
        except (TypeError, NotImplementedError, ValueError):
            enc = tokenizer(clean, truncation=True, max_length=max_seq_len, return_tensors="pt")

        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        acts = extract_residual_activations(
            model,
            input_ids,
            attention_mask=attention_mask,
            layer_indices=[layer_index],
            pooling="none",
        )[layer_index][0]  # (T, D) float32 on CPU

        seq_ids = input_ids[0].detach().cpu().tolist()
        keep_indices: list[int] = []
        for idx, tid in enumerate(seq_ids):
            if total + len(keep_indices) >= max_tokens:
                break
            if tid in special_ids:
                continue
            if offsets is not None and idx < len(offsets):
                c0, c1 = offsets[idx]
                tok_txt = clean[c0:c1] if c1 > c0 else tokenizer.decode([tid])
                snippet = make_token_snippet(clean, c0, c1) if c1 > c0 else tok_txt
            else:
                tok_txt = tokenizer.decode([tid])
                snippet = clean[:120]
            keep_indices.append(idx)
            records.append((doc_id, tok_txt, snippet))

        if keep_indices:
            act_chunks.append(acts[keep_indices].to(torch.float16))
            total += len(keep_indices)

    if not act_chunks:
        raise RuntimeError("No token activations extracted for SAE training")
    return torch.cat(act_chunks, dim=0), records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a Tiny Top-K SAE on layer l* on Colab GPU.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--pairs-jsonl", required=True, help="Contrastive pairs JSONL for corpus & feature ranking.")
    parser.add_argument("--extra-corpus-jsonl", default=None, help="Optional extra JSONL with English texts for activation volume.")
    parser.add_argument("--output-dir", default="/content/sae_out")
    parser.add_argument("--max-tokens", type=int, default=150000)
    parser.add_argument("--expansion-factor", type=int, default=8)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--top-per-polarity", type=int, default=20)
    parser.add_argument("--examples-per-feature", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args(argv)

    _bootstrap_environment()

    import torch
    from dataclasses import replace
    from webnovel_tl import (
        ContrastiveSplit,
        SAEFeatureCatalog,
        TopKSAEConfig,
        collect_top_activating_examples,
        dump_sae_catalog_json,
        load_contrastive_jsonl,
        rank_translationese_features,
        save_sae_checkpoint,
        train_topk_sae,
    )

    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    corpus_docs: list[tuple[str, str]] = []
    for p in pairs:
        corpus_docs.append((f"{p.pair_id}:bad", p.bad_en))
        corpus_docs.append((f"{p.pair_id}:good", p.good_en))

    if args.extra_corpus_jsonl and Path(args.extra_corpus_jsonl).is_file():
        for idx, line in enumerate(
            Path(args.extra_corpus_jsonl).read_text(encoding="utf-8-sig").splitlines()
        ):
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = obj.get("assistant_response") or obj.get("text") or obj.get("candidate") or ""
            if isinstance(txt, str) and txt.strip():
                corpus_docs.append((f"extra:{idx}", txt.strip()))

    model, tokenizer, _, _ = _load_model_and_tokenizer(args)
    model_slug = args.slug or _sanitize_slug(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[sae] Extracting up to {args.max_tokens:,} token activations at layer {args.layer}...", flush=True)
    token_acts_fp16, token_records = _extract_token_bank(
        model,
        tokenizer,
        corpus_docs,
        layer_index=args.layer,
        max_tokens=args.max_tokens,
    )
    print(
        f"[sae] Captured {token_acts_fp16.shape[0]:,} tokens x d={token_acts_fp16.shape[1]} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Extract eval split bad/good token activations for feature selectivity ranking.
    eval_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]
    eval_good_acts, _ = _extract_token_bank(
        model,
        tokenizer,
        [(f"{p.pair_id}:good", p.good_en) for p in eval_pairs],
        layer_index=args.layer,
        max_tokens=30000,
    )
    eval_bad_acts, _ = _extract_token_bank(
        model,
        tokenizer,
        [(f"{p.pair_id}:bad", p.bad_en) for p in eval_pairs],
        layer_index=args.layer,
        max_tokens=30000,
    )

    # Free LLM VRAM before training the SAE cleanly on CUDA.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cfg = TopKSAEConfig(
        d_in=int(token_acts_fp16.shape[1]),
        expansion_factor=args.expansion_factor,
        k=args.k,
    )
    t1 = time.perf_counter()
    sae, report = train_topk_sae(
        token_acts_fp16.float(),
        cfg,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )
    print(
        f"[sae] Trained in {time.perf_counter() - t1:.1f}s | "
        f"MSE {report.initial_mse:.5f} -> {report.final_mse:.5f} | "
        f"R2={report.explained_variance:.4f} | L0={report.mean_l0:.1f} | "
        f"dead={report.dead_latent_fraction * 100:.2f}%",
        flush=True,
    )

    ranked = rank_translationese_features(
        sae,
        eval_good_acts.float(),
        eval_bad_acts.float(),
        top_per_polarity=args.top_per_polarity,
    )
    top_examples = collect_top_activating_examples(
        sae,
        token_acts_fp16.float(),
        token_records,
        feature_ids=[f.feature_id for f in ranked],
        top_n=args.examples_per_feature,
    )
    enriched = tuple(
        replace(feat, examples=top_examples.get(feat.feature_id, ())) for feat in ranked
    )

    catalog = SAEFeatureCatalog(
        model_id=args.model,
        layer_index=args.layer,
        training=report,
        features=enriched,
    )
    ckpt_path = out_dir / f"topk_sae_{model_slug}_L{args.layer}.pt"
    cat_path = out_dir / f"sae_catalog_{model_slug}_L{args.layer}.json"
    save_sae_checkpoint(sae, ckpt_path)
    cat_path.write_text(dump_sae_catalog_json(catalog), encoding="utf-8")
    print(f"[done] Saved SAE checkpoint -> {ckpt_path} and catalog -> {cat_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
