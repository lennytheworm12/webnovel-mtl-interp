#!/usr/bin/env python3
"""Colab GPU runner for Part 2 Mechanistic Interpretability:
1. ``probe-sweep``: Layer-by-layer CAA & L2 Linear Probe sweep + OOD generalization + 3x3 sub-factor geometry.
2. ``xray-dump``: Token-level Translationese X-Ray JSON IR extraction + anti-BS validation.
3. ``steer-sweep``: Causal residual steering sweep (additive +/- alpha, directional ablation, random control).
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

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


@dataclass(frozen=True)
class SteeringSpec:
    """Parsed causal steering arm specification (e.g., 'add:+0.08', 'ablate:1.0', 'random:+0.08')."""

    kind: Literal["add", "ablate", "random"]
    alpha: float
    tag: str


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
                "transformers>=5.27.0",
                "peft",
                "bitsandbytes",
                "accelerate",
                "scikit-learn",
            ]
        )
    return repo_root


def _sanitize_slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower() or "model"


def parse_steering_grid(raw: str) -> tuple[SteeringSpec, ...]:
    """Parse comma-separated specs like 'add:-0.12,add:0.0,add:0.08,ablate:1.0,random:0.08'."""
    specs: list[SteeringSpec] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if ":" not in cleaned:
            raise ValueError(f"Steering spec must be KIND:ALPHA, got {cleaned!r}")
        kind_raw, alpha_raw = cleaned.split(":", 1)
        kind = kind_raw.strip().lower()
        if kind not in {"add", "ablate", "random"}:
            raise ValueError(f"Unsupported steering kind {kind!r}; expected add|ablate|random")
        alpha = float(alpha_raw.strip())
        if kind == "ablate" and alpha < 0.0:
            raise ValueError(f"ablate requires alpha >= 0, got {alpha}")
        sign = "neg" if alpha < 0 else "pos"
        mag = f"{abs(alpha):.3f}".rstrip("0").rstrip(".").replace(".", "p")
        tag = f"{kind}_0" if alpha == 0.0 else f"{kind}_{sign}{mag}"
        specs.append(SteeringSpec(kind=kind, alpha=alpha, tag=tag))  # type: ignore[arg-type]
    if not specs:
        raise ValueError("Steering grid must contain at least one spec")
    return tuple(specs)


def parse_ood_pair_spec(raw: str) -> tuple[str, Path, Path]:
    """Parse 'LABEL=BAD_JSONL::GOOD_JSONL' for real OOD generalization probes."""
    if "=" not in raw or "::" not in raw:
        raise ValueError(f"--ood-pair must be LABEL=BAD_JSONL::GOOD_JSONL, got {raw!r}")
    label, paths_part = raw.split("=", 1)
    bad_s, good_s = paths_part.split("::", 1)
    if not label.strip() or not bad_s.strip() or not good_s.strip():
        raise ValueError(f"Invalid --ood-pair: {raw!r}")
    return label.strip(), Path(bad_s.strip()), Path(good_s.strip())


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
        eos_first = _normalize_token_ids(tokenizer.eos_token_id)[0]
        tokenizer.pad_token_id = eos_first
    model = _load_4bit_model(
        args.model,
        quantization_config=bnb_config,
        compute_dtype=compute_dtype,
        revision=args.revision,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    if getattr(args, "adapter", None):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, tokenizer, compute_dtype, _resolve_pad_token_id(tokenizer, model)


def _extract_mean_vectors_batched(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 8,
    max_length: int = 512,
    layer_indices: Sequence[int] | None = None,
) -> dict[int, list[list[float]]]:
    """Capture mean-pooled residual vectors across texts in bounded batches."""
    import torch
    from webnovel_tl.interp import extract_residual_activations, resolve_text_layers_with_path

    layers, _ = resolve_text_layers_with_path(model)
    target_layers = list(range(len(layers))) if layer_indices is None else list(layer_indices)
    collected: dict[int, list[list[float]]] = {idx: [] for idx in target_layers}

    device = getattr(model, "device", None) or next(layers[0].parameters()).device
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        pooled = extract_residual_activations(
            model,
            input_ids,
            attention_mask=attention_mask,
            layer_indices=target_layers,
            pooling="mean",
        )
        for idx in target_layers:
            collected[idx].extend(pooled[idx].tolist())
    return collected


def _run_probe_sweep(args: argparse.Namespace) -> int:
    from webnovel_tl import (
        ContrastiveSplit,
        SubFactor,
        compute_auroc,
        compute_cosine_matrix,
        dump_direction_json,
        fit_caa_direction,
        fit_linear_probe,
        load_contrastive_jsonl,
        load_jsonl,
        resolve_text_layers_with_path,
    )

    pairs = load_contrastive_jsonl(Path(args.pairs_jsonl).read_text(encoding="utf-8-sig"))
    train_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_TRAIN]
    eval_pairs = [p for p in pairs if p.split == ContrastiveSplit.PROBE_EVAL]
    if not train_pairs or not eval_pairs:
        raise ValueError("contrastive_pairs must have both probe_train and probe_eval splits")

    ood_sets: list[tuple[str, list[str], list[str]]] = []
    for raw_spec in args.ood_pair:
        lbl, bad_p, good_p = parse_ood_pair_spec(raw_spec)
        bad_doc = load_jsonl(bad_p.read_text(encoding="utf-8-sig"))
        good_doc = load_jsonl(good_p.read_text(encoding="utf-8-sig"))
        bad_texts = [s.candidate or s.mtl or "" for s in bad_doc.segments]
        good_texts = [s.candidate or s.human or "" for s in good_doc.segments]
        paired = [(b.strip(), g.strip()) for b, g in zip(bad_texts, good_texts) if b.strip() and g.strip()]
        ood_sets.append((lbl, [b for b, _ in paired], [g for _, g in paired]))

    model, tokenizer, _, _ = _load_model_and_tokenizer(args)
    layers, layers_path = resolve_text_layers_with_path(model)
    num_layers = len(layers)
    model_slug = args.slug or _sanitize_slug(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[probe] model={args.model} layers={num_layers} ({layers_path})", flush=True)

    t0 = time.perf_counter()
    tr_good = _extract_mean_vectors_batched(
        model, tokenizer, [p.good_en for p in train_pairs], batch_size=args.batch_size
    )
    tr_bad = _extract_mean_vectors_batched(
        model, tokenizer, [p.bad_en for p in train_pairs], batch_size=args.batch_size
    )
    ev_good = _extract_mean_vectors_batched(
        model, tokenizer, [p.good_en for p in eval_pairs], batch_size=args.batch_size
    )
    ev_bad = _extract_mean_vectors_batched(
        model, tokenizer, [p.bad_en for p in eval_pairs], batch_size=args.batch_size
    )

    ood_acts: dict[str, tuple[dict[int, list[list[float]]], dict[int, list[list[float]]]]] = {}
    for lbl, b_texts, g_texts in ood_sets:
        print(f"[probe] Capturing OOD domain {lbl!r} ({len(b_texts)} pairs)...", flush=True)
        ood_acts[lbl] = (
            _extract_mean_vectors_batched(model, tokenizer, b_texts, batch_size=args.batch_size),
            _extract_mean_vectors_batched(model, tokenizer, g_texts, batch_size=args.batch_size),
        )

    layer_rows: list[dict[str, Any]] = []
    caa_artifacts: dict[int, Any] = {}
    probe_artifacts: dict[int, Any] = {}

    for layer_idx in range(num_layers):
        caa_art, caa_met = fit_caa_direction(
            tr_good[layer_idx],
            tr_bad[layer_idx],
            model_id=args.model,
            layer_index=layer_idx,
            label="overall_caa",
            eval_good=ev_good[layer_idx],
            eval_bad=ev_bad[layer_idx],
        )
        probe_art, probe_met = fit_linear_probe(
            tr_good[layer_idx],
            tr_bad[layer_idx],
            model_id=args.model,
            layer_index=layer_idx,
            label="overall_probe",
            c=args.probe_c,
            eval_good=ev_good[layer_idx],
            eval_bad=ev_bad[layer_idx],
        )
        caa_artifacts[layer_idx] = caa_art
        probe_artifacts[layer_idx] = probe_art

        ood_scores: dict[str, dict[str, float]] = {}
        for lbl, (b_map, g_map) in ood_acts.items():
            b_vecs = b_map[layer_idx]
            g_vecs = g_map[layer_idx]
            y = [1] * len(g_vecs) + [0] * len(b_vecs)
            caa_s = [sum(a * b for a, b in zip(v, caa_art.direction)) for v in (*g_vecs, *b_vecs)]
            prb_s = [sum(a * b for a, b in zip(v, probe_art.direction)) for v in (*g_vecs, *b_vecs)]
            ood_scores[lbl] = {
                "caa_auroc": round(compute_auroc(y, caa_s), 6),
                "probe_auroc": round(compute_auroc(y, prb_s), 6),
            }

        mean_ood_probe = (
            sum(v["probe_auroc"] for v in ood_scores.values()) / len(ood_scores)
            if ood_scores
            else float(probe_met.eval_auroc or 0.0)
        )
        layer_rows.append(
            {
                "layer": layer_idx,
                "depth_frac": round((layer_idx + 1) / num_layers, 4),
                "caa_train_auroc": caa_met.train_auroc,
                "caa_eval_auroc": caa_met.eval_auroc,
                "probe_train_auroc": probe_met.train_auroc,
                "probe_eval_auroc": probe_met.eval_auroc,
                "probe_eval_acc": probe_met.eval_accuracy,
                "mean_residual_norm": round(caa_art.mean_residual_norm, 4),
                "ood": ood_scores,
                "selection_auroc": round(mean_ood_probe, 6),
            }
        )

    best_row = max(layer_rows, key=lambda r: (r["selection_auroc"], r["probe_eval_auroc"] or 0.0))
    best_layer = int(best_row["layer"])
    print(
        f"[probe] Best layer l*={best_layer}/{num_layers - 1} "
        f"(selection_auroc={best_row['selection_auroc']:.4f}, eval_auroc={best_row['probe_eval_auroc']})",
        flush=True,
    )

    # Save best-layer CAA & Probe artifacts.
    (out_dir / f"direction_{model_slug}_L{best_layer}_caa.json").write_text(
        dump_direction_json(caa_artifacts[best_layer]), encoding="utf-8"
    )
    (out_dir / f"direction_{model_slug}_L{best_layer}_probe.json").write_text(
        dump_direction_json(probe_artifacts[best_layer]), encoding="utf-8"
    )

    # Sub-Factor Disentanglement geometry at best_layer.
    focused_factors = (
        SubFactor.IDIOM_CALQUE,
        SubFactor.DIALOGUE_HONORIFIC,
        SubFactor.SYNTAX_RHYTHM,
    )
    subfactor_dirs: dict[str, Sequence[float]] = {
        "overall_caa": caa_artifacts[best_layer].direction,
    }
    subfactor_metrics: dict[str, dict[str, Any]] = {}
    for sf in focused_factors:
        tr_idx = [i for i, p in enumerate(train_pairs) if p.sub_factor == sf]
        ev_idx = [i for i, p in enumerate(eval_pairs) if p.sub_factor == sf]
        if len(tr_idx) < 4:
            continue
        sf_art, sf_met = fit_caa_direction(
            [tr_good[best_layer][i] for i in tr_idx],
            [tr_bad[best_layer][i] for i in tr_idx],
            model_id=args.model,
            layer_index=best_layer,
            label=sf.value,
            eval_good=[ev_good[best_layer][i] for i in ev_idx] if ev_idx else None,
            eval_bad=[ev_bad[best_layer][i] for i in ev_idx] if ev_idx else None,
        )
        subfactor_dirs[sf.value] = sf_art.direction
        subfactor_metrics[sf.value] = sf_met.to_dict()
        (out_dir / f"direction_{model_slug}_L{best_layer}_{sf.value}.json").write_text(
            dump_direction_json(sf_art), encoding="utf-8"
        )

    cosine_mat = compute_cosine_matrix(subfactor_dirs)
    summary = {
        "model_id": args.model,
        "model_slug": model_slug,
        "layers_path": layers_path,
        "num_layers": num_layers,
        "best_layer": best_layer,
        "train_pairs": len(train_pairs),
        "eval_pairs": len(eval_pairs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "layers": layer_rows,
        "subfactor_metrics": subfactor_metrics,
        "subfactor_cosine_matrix": cosine_mat,
    }
    summary_path = out_dir / f"probe_sweep_{model_slug}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {summary_path}", flush=True)
    return 0


def _run_xray_dump(args: argparse.Namespace) -> int:
    from webnovel_tl import (
        dump_xray_json,
        load_direction_json,
        load_jsonl,
        score_token_xray,
        validate_xray_documents,
    )

    direction = load_direction_json(Path(args.direction_json).read_text(encoding="utf-8"))
    ref_doc = load_jsonl(Path(args.input_jsonl).read_text(encoding="utf-8-sig"))
    model, tokenizer, _, _ = _load_model_and_tokenizer(args)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xray_docs = []
    raw_ko_map: dict[str, str] = {}

    for seg in ref_doc.segments[: args.max_segments]:
        text = getattr(seg, args.track) or ""
        if not text.strip():
            continue
        doc_id = f"{ref_doc.case_id}:{args.track}:{seg.index:04d}"
        xdoc = score_token_xray(
            model,
            tokenizer,
            text.strip(),
            direction,
            doc_id=doc_id,
            metadata={"case_id": ref_doc.case_id, "track": args.track, "seg_index": str(seg.index)},
        )
        xray_docs.append(xdoc)
        raw_ko_map[doc_id] = seg.raw
        (out_dir / f"{doc_id.replace(':', '_')}.xray.json").write_text(
            dump_xray_json(xdoc), encoding="utf-8"
        )

    val_report = validate_xray_documents(xray_docs, raw_ko_by_doc=raw_ko_map)
    (out_dir / f"xray_validation_{ref_doc.case_id}_{args.track}.json").write_text(
        json.dumps(val_report.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"xray_validation_{ref_doc.case_id}_{args.track}.md").write_text(
        val_report.render_markdown(), encoding="utf-8"
    )
    print(val_report.render_markdown(), flush=True)
    return 0


def _run_steer_sweep(args: argparse.Namespace) -> int:
    import torch
    from webnovel_tl import (
        RepairConfig,
        RepairMode,
        SteeringContext,
        SteeringMode,
        TranslateConfig,
        dump_jsonl,
        load_direction_json,
        load_jsonl,
        random_unit_direction,
        repair_document,
        translate_document,
    )

    direction = load_direction_json(Path(args.direction_json).read_text(encoding="utf-8"))
    grid = parse_steering_grid(args.grid)
    ref_doc = load_jsonl(Path(args.input_jsonl).read_text(encoding="utf-8-sig"))
    draft_texts: list[str] | None = None
    if args.mode in {"bilingual", "monolingual"}:
        if args.draft_jsonl:
            draft_doc = load_jsonl(Path(args.draft_jsonl).read_text(encoding="utf-8-sig"))
            dmap = {s.index: (s.candidate or s.mtl or "") for s in draft_doc.segments}
            draft_texts = [dmap[s.index] for s in ref_doc.segments]
        else:
            draft_texts = [s.mtl or "" for s in ref_doc.segments]

    model, tokenizer, _, pad_id = _load_model_and_tokenizer(args)
    eos_ids = _normalize_token_ids(
        tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)
    )
    eos_stop = _format_eos_token_ids(eos_ids)
    model_slug = args.slug or _sanitize_slug(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_layers = (
        [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        if args.layers
        else [direction.layer_index]
    )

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

    backend = _GreedyBackend()
    rand_vec = random_unit_direction(direction.hidden_size, seed=args.random_seed)

    for spec in grid:
        out_path = out_dir / f"{ref_doc.case_id}_{model_slug}_{args.mode}_L{'-'.join(map(str, target_layers))}_{spec.tag}.jsonl"
        if args.skip_existing and out_path.is_file():
            print(f"[skip] {out_path.name}", flush=True)
            continue

        steer_vec: Any = rand_vec if spec.kind == "random" else direction
        steer_mode = SteeringMode.ABLATE if spec.kind == "ablate" else SteeringMode.ADD
        t0 = time.perf_counter()
        with SteeringContext(
            model,
            layer_indices=target_layers,
            direction=steer_vec,
            alpha=spec.alpha,
            mode=steer_mode,
            scale=direction.mean_residual_norm,
            apply_to=args.apply_to,
        ):
            if args.mode == "from_scratch":
                cfg = TranslateConfig(
                    max_chunk_chars=args.max_chunk_chars,
                    max_chunk_paragraphs=args.max_chunk_paragraphs,
                    rolling_tail_paragraphs=args.rolling_tail,
                    source_lang=ref_doc.source_lang,
                    genre=ref_doc.genre,
                )
                scored, res = translate_document(ref_doc, backend, config=cfg)
                warnings = res.warnings
            else:
                rcfg = RepairConfig(
                    mode=RepairMode(args.mode),
                    max_chunk_chars=args.max_chunk_chars,
                    max_chunk_paragraphs=args.max_chunk_paragraphs,
                    rolling_tail_paragraphs=args.rolling_tail,
                    source_lang=ref_doc.source_lang,
                    genre=ref_doc.genre,
                )
                scored, rres = repair_document(
                    ref_doc, backend, draft_texts=draft_texts, config=rcfg
                )
                warnings = rres.warnings

        out_path.write_text(dump_jsonl(scored), encoding="utf-8")
        print(
            f"[steer] {spec.tag} -> {out_path.name} in {time.perf_counter() - t0:.1f}s "
            f"(warnings={len(warnings)})",
            flush=True,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part 2 Mechanistic Interpretability Colab runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=True)
        p.add_argument("--adapter", default=None)
        p.add_argument("--slug", default=None)
        p.add_argument("--trust-remote-code", action="store_true")
        p.add_argument("--revision", default=None)
        p.add_argument("--output-dir", required=True)

    p_probe = sub.add_parser("probe-sweep", help="Layer sweep CAA + Linear Probe + OOD + Sub-factors.")
    _add_model_args(p_probe)
    p_probe.add_argument("--pairs-jsonl", required=True)
    p_probe.add_argument("--ood-pair", action="append", default=[], help="LABEL=BAD_JSONL::GOOD_JSONL")
    p_probe.add_argument("--batch-size", type=int, default=8)
    p_probe.add_argument("--probe-c", type=float, default=1.0)

    p_xray = sub.add_parser("xray-dump", help="Dump token-level XRayDocuments + anti-BS validation.")
    _add_model_args(p_xray)
    p_xray.add_argument("--direction-json", required=True)
    p_xray.add_argument("--input-jsonl", required=True)
    p_xray.add_argument("--track", choices=["mtl", "candidate", "human"], default="mtl")
    p_xray.add_argument("--max-segments", type=int, default=50)

    p_steer = sub.add_parser("steer-sweep", help="Run causal steering grid (CAA, ablation, random control).")
    _add_model_args(p_steer)
    p_steer.add_argument("--direction-json", required=True)
    p_steer.add_argument("--input-jsonl", required=True)
    p_steer.add_argument("--draft-jsonl", default=None)
    p_steer.add_argument("--mode", choices=["from_scratch", "bilingual", "monolingual"], default="from_scratch")
    p_steer.add_argument("--grid", default="add:-0.12,add:0.0,add:0.04,add:0.08,add:0.12,ablate:1.0,random:0.08")
    p_steer.add_argument("--layers", default=None, help="Comma-separated layer indices (default: direction.layer_index)")
    p_steer.add_argument("--apply-to", choices=["all", "generation", "last_token"], default="all")
    p_steer.add_argument("--random-seed", type=int, default=42)
    p_steer.add_argument("--rolling-tail", type=int, default=3)
    p_steer.add_argument("--max-chunk-paragraphs", type=int, default=8)
    p_steer.add_argument("--max-chunk-chars", type=int, default=1200)
    p_steer.add_argument("--max-new-tokens", type=int, default=1024)
    p_steer.add_argument("--repetition-penalty", type=float, default=1.08)
    p_steer.add_argument("--skip-existing", action="store_true")

    args = parser.parse_args(argv)
    _bootstrap_environment()

    if args.command == "probe-sweep":
        return _run_probe_sweep(args)
    if args.command == "xray-dump":
        return _run_xray_dump(args)
    if args.command == "steer-sweep":
        return _run_steer_sweep(args)
    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
