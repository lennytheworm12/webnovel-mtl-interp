#!/usr/bin/env python3
"""Colab 4-bit runner for Part 1 MTL-Repair benchmarks and residual-hook verification.

Supports:
- ``--verify-hooks``: Day 1-2 forward-hook + causal steering smoke test on the loaded model.
- ``--modes from_scratch,bilingual,monolingual``: Apples-to-apples decoding sweep over either
  a single ComparisonDocument (``--input-jsonl``) or an OOD eval pack (``--pack-dir``).
- Draft sources: external aligned JSONL (e.g. NLLB-200-600M candidate track) OR the built-in
  ``mtl`` track inside the reference ComparisonDocument (``--draft-track mtl``).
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

RunMode = Literal["from_scratch", "bilingual", "monolingual"]
_VALID_MODES: tuple[RunMode, ...] = ("from_scratch", "bilingual", "monolingual")


@dataclass(frozen=True)
class RepairJob:
    """Single document + draft + decoding mode execution unit."""

    case_id: str
    input_path: Path
    mode: RunMode
    rolling_tail: int
    draft_path: Path | None
    draft_track: Literal["mtl", "candidate"]
    draft_label: str
    output_path: Path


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

    for pkg in ("peft", "bitsandbytes", "accelerate"):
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
            ]
        )
    return repo_root


def _sanitize_slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower() or "model"


def parse_modes(raw: str) -> tuple[RunMode, ...]:
    """Parse and validate comma-separated execution modes."""
    modes: list[RunMode] = []
    for item in raw.split(","):
        cleaned = item.strip().lower()
        if not cleaned:
            continue
        if cleaned not in _VALID_MODES:
            raise ValueError(f"Unsupported mode {cleaned!r}; expected one of {_VALID_MODES}")
        if cleaned not in modes:
            modes.append(cleaned)  # type: ignore[arg-type]
    if not modes:
        raise ValueError("--modes must specify at least one valid mode")
    return tuple(modes)


def build_output_filename(
    case_id: str,
    model_slug: str,
    mode: RunMode,
    draft_label: str,
) -> str:
    """Deterministic output JSONL filename encoding case, model, mode, and draft source."""
    if mode == "from_scratch":
        return f"{case_id}_{model_slug}_from_scratch.jsonl"
    return f"{case_id}_{model_slug}_{mode}_{_sanitize_slug(draft_label)}.jsonl"


def load_aligned_draft_texts(
    ref_doc: Any,
    *,
    draft_path: Path | None,
    draft_track: Literal["mtl", "candidate"],
) -> tuple[str, ...]:
    """Load 1-to-1 segment draft strings from an external JSONL file or ref_doc's mtl track."""
    from webnovel_tl import load_jsonl, resolve_document_draft_texts

    if draft_path is None:
        return resolve_document_draft_texts(ref_doc, draft_track=draft_track)

    draft_doc = load_jsonl(draft_path.read_text(encoding="utf-8-sig"))
    draft_map = {seg.index: (getattr(seg, draft_track) or "") for seg in draft_doc.segments}
    expected_indices = [seg.index for seg in ref_doc.segments]
    missing = [idx for idx in expected_indices if idx not in draft_map]
    if missing:
        raise ValueError(
            f"Draft file {draft_path} missing {len(missing)} segment(s) for "
            f"{ref_doc.case_id!r}: {missing[:5]}"
        )
    ordered = [draft_map[idx] for idx in expected_indices]
    return resolve_document_draft_texts(ref_doc, draft_texts=ordered)


def plan_repair_jobs(
    *,
    modes: Sequence[RunMode],
    model_slug: str,
    output_dir: Path,
    input_jsonl: Path | None = None,
    draft_jsonl: Path | None = None,
    draft_track: Literal["mtl", "candidate"] = "candidate",
    draft_label: str = "nllb",
    rolling_tail: int = 3,
    pack_dir: Path | None = None,
    draft_dir: Path | None = None,
    draft_slug: str = "nllb_200_distilled_600m",
    cases_filter: Sequence[str] | None = None,
) -> list[RepairJob]:
    """Build an explicit, deterministic list of RepairJob specs before loading the GPU model."""
    from webnovel_tl import load_jsonl

    jobs: list[RepairJob] = []
    if input_jsonl is not None:
        doc = load_jsonl(input_jsonl.read_text(encoding="utf-8-sig"))
        for mode in modes:
            out_name = build_output_filename(doc.case_id, model_slug, mode, draft_label)
            jobs.append(
                RepairJob(
                    case_id=doc.case_id,
                    input_path=input_jsonl,
                    mode=mode,
                    rolling_tail=rolling_tail,
                    draft_path=draft_jsonl if mode != "from_scratch" else None,
                    draft_track=draft_track,
                    draft_label=draft_label,
                    output_path=output_dir / out_name,
                )
            )
        return jobs

    if pack_dir is None:
        raise ValueError("Either --input-jsonl or --pack-dir must be provided")

    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = list(manifest["cases"])
    if cases_filter:
        available = {str(c["case_id"]) for c in cases}
        missing = [c for c in cases_filter if c not in available]
        if missing:
            raise ValueError(
                f"--cases requested unknown case_id(s): {missing} (available={sorted(available)})"
            )
        wanted = set(cases_filter)
        cases = [c for c in cases if str(c["case_id"]) in wanted]

    for case in cases:
        case_id = str(case["case_id"])
        case_tail = int(case.get("rolling_tail_paragraphs", rolling_tail))
        in_path = pack_dir / str(case["file"])
        for mode in modes:
            resolved_draft_path: Path | None = None
            if mode != "from_scratch":
                if draft_dir is not None:
                    resolved_draft_path = draft_dir / f"{case_id}_{draft_slug}.jsonl"
                    if not resolved_draft_path.is_file():
                        raise FileNotFoundError(
                            f"Missing rough MTL draft file for {case_id}: {resolved_draft_path}"
                        )
                elif draft_track != "mtl":
                    raise ValueError(
                        f"Pack mode {mode!r} requires --draft-dir or --draft-track mtl"
                    )
            out_name = build_output_filename(case_id, model_slug, mode, draft_label)
            jobs.append(
                RepairJob(
                    case_id=case_id,
                    input_path=in_path,
                    mode=mode,
                    rolling_tail=case_tail,
                    draft_path=resolved_draft_path,
                    draft_track=draft_track,
                    draft_label=draft_label,
                    output_path=output_dir / out_name,
                )
            )

    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Part 1 MTL-Repair sweeps and Day 1-2 hook verification on Colab GPU."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--slug", default=None)
    parser.add_argument(
        "--modes",
        default="bilingual,monolingual",
        help="Comma-separated modes: from_scratch,bilingual,monolingual",
    )
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--draft-jsonl", default=None)
    parser.add_argument("--draft-track", choices=["mtl", "candidate"], default="candidate")
    parser.add_argument("--draft-label", default="nllb")
    parser.add_argument("--pack-dir", default=None)
    parser.add_argument("--draft-dir", default=None)
    parser.add_argument("--draft-slug", default="nllb_200_distilled_600m")
    parser.add_argument("--cases", default=None)
    parser.add_argument("--output-dir", default="/content/mtl_repair_out")
    parser.add_argument("--rolling-tail", type=int, default=3)
    parser.add_argument("--max-chunk-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-chars", type=int, default=1200)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--include-draft-issues", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify-hooks", action="store_true")
    parser.add_argument("--hooks-only", action="store_true")
    parser.add_argument("--hook-report-json", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision", default=None)
    args, _unknown = parser.parse_known_args(argv)

    _bootstrap_environment()

    import torch
    import transformers
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from webnovel_tl import (
        RepairConfig,
        RepairMode,
        TranslateConfig,
        dump_jsonl,
        load_jsonl,
        repair_document,
        translate_document,
        verify_model_hooks,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    model_slug = args.slug.strip() if args.slug and args.slug.strip() else _sanitize_slug(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[RepairJob] = []
    if not args.hooks_only:
        modes = parse_modes(args.modes)
        cases_filter = (
            [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
        )
        jobs = plan_repair_jobs(
            modes=modes,
            model_slug=model_slug,
            output_dir=out_dir,
            input_jsonl=Path(args.input_jsonl) if args.input_jsonl else None,
            draft_jsonl=Path(args.draft_jsonl) if args.draft_jsonl else None,
            draft_track=args.draft_track,
            draft_label=args.draft_label,
            rolling_tail=args.rolling_tail,
            pack_dir=Path(args.pack_dir) if args.pack_dir else None,
            draft_dir=Path(args.draft_dir) if args.draft_dir else None,
            draft_slug=args.draft_slug,
            cases_filter=cases_filter,
        )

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

        print(f"[adapter] Loading PEFT LoRA adapter from {args.adapter}...", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    pad_id = _resolve_pad_token_id(tokenizer, model)
    eos_ids = _normalize_token_ids(
        tokenizer.eos_token_id,
        getattr(model.generation_config, "eos_token_id", None),
    )
    eos_stop = _format_eos_token_ids(eos_ids)
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)}, dtype={compute_dtype}, "
        f"transformers={transformers.__version__}, model={args.model}, "
        f"rep_penalty={args.repetition_penalty}, eos_stop={eos_stop}",
        flush=True,
    )

    if args.verify_hooks or args.hooks_only:
        hook_rep = verify_model_hooks(model, tokenizer, model_id=args.model)
        report_payload = json.dumps(hook_rep.to_dict(), indent=2)
        print(f"[hooks] Verification complete:\n{report_payload}", flush=True)
        if not hook_rep.hooks_cleaned_up:
            raise RuntimeError("Forward hooks were not cleaned up after verification!")
        if hook_rep.steering_delta_l2 <= 0.0:
            raise RuntimeError("Causal steering hook produced zero activation delta!")
        report_path = (
            Path(args.hook_report_json)
            if args.hook_report_json
            else out_dir / f"hook_verify_{model_slug}.json"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_payload + "\n", encoding="utf-8")

    if args.hooks_only:
        return 0

    class _GreedyHFBackend:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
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

    backend = _GreedyHFBackend()
    summary: list[dict[str, Any]] = []

    for job in jobs:
        if args.skip_existing and job.output_path.is_file():
            print(f"[skip] {job.output_path.name} already exists", flush=True)
            continue

        ref_doc = load_jsonl(job.input_path.read_text(encoding="utf-8-sig"))
        print(
            f"[run] case={job.case_id} mode={job.mode} draft={job.draft_label} "
            f"segs={len(ref_doc.segments)} tail={job.rolling_tail} chunk={args.max_chunk_paragraphs}",
            flush=True,
        )
        t0 = time.perf_counter()
        if job.mode == "from_scratch":
            tl_cfg = TranslateConfig(
                max_chunk_chars=args.max_chunk_chars,
                max_chunk_paragraphs=args.max_chunk_paragraphs,
                rolling_tail_paragraphs=job.rolling_tail,
                source_lang=ref_doc.source_lang,
                genre=ref_doc.genre,
            )
            scored_doc, res = translate_document(ref_doc, backend, config=tl_cfg)
            chunk_count = res.chunk_count
            warnings = list(res.warnings)
        else:
            draft_texts = load_aligned_draft_texts(
                ref_doc,
                draft_path=job.draft_path,
                draft_track=job.draft_track,
            )
            rep_cfg = RepairConfig(
                mode=RepairMode(job.mode),
                max_chunk_chars=args.max_chunk_chars,
                max_chunk_paragraphs=args.max_chunk_paragraphs,
                rolling_tail_paragraphs=job.rolling_tail,
                source_lang=ref_doc.source_lang,
                genre=ref_doc.genre,
                include_draft_issues=bool(args.include_draft_issues),
            )
            scored_doc, rep_res = repair_document(
                ref_doc,
                backend,
                draft_texts=draft_texts,
                config=rep_cfg,
            )
            chunk_count = rep_res.chunk_count
            warnings = list(rep_res.warnings)

        elapsed = time.perf_counter() - t0
        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_path.write_text(dump_jsonl(scored_doc), encoding="utf-8")
        empty_count = sum(1 for seg in scored_doc.segments if not (seg.candidate or "").strip())
        print(
            f"  -> wrote {job.output_path.name} in {elapsed:.1f}s "
            f"(chunks={chunk_count}, warnings={len(warnings)}, empty={empty_count})",
            flush=True,
        )
        summary.append(
            {
                "case_id": job.case_id,
                "mode": job.mode,
                "draft_label": job.draft_label,
                "output_file": job.output_path.name,
                "chunks": chunk_count,
                "warnings": len(warnings),
                "empty_segments": empty_count,
                "elapsed_s": round(elapsed, 2),
            }
        )

    summary_path = out_dir / f"run_summary_{model_slug}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
