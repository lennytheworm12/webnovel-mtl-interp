"""Tests for Experiment 5: steering on the fine-tuned model (runner + scorer)."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import run_finetuned_steer_colab as runner  # noqa: E402
import score_finetuned_steer as scorer  # noqa: E402
from webnovel_tl import (  # noqa: E402
    ContrastivePair,
    ContrastiveSplit,
    SubFactor,
    dump_contrastive_jsonl,
    load_jsonl,
)


def test_primary_and_control_arms_match_except_for_direction() -> None:
    arms = {a.tag: a for a in runner.ARMS}
    primary, control = arms[runner.PRIMARY_ARM], arms[runner.CONTROL_ARM]
    assert primary.weights == control.weights == "tuned"
    assert [(k.layer, k.alpha) for k in primary.knobs] == [(k.layer, k.alpha) for k in control.knobs]
    assert {k.label for k in control.knobs} == {runner.RANDOM}
    assert arms["tuned_combo_transfer"].knobs == primary.knobs
    assert arms["tuned_combo_transfer"].fitted_on == "untuned"


def test_select_named_keeps_order_and_rejects_unknown() -> None:
    assert runner.select_named("b, a", ["a", "b", "c"], what="arm") == ("a", "b")
    assert runner.select_named(None, ["a", "b"], what="arm") == ("a", "b")
    with pytest.raises(ValueError, match="nope"):
        runner.select_named("nope", ["a"], what="arm")
    with pytest.raises(ValueError):
        runner.select_named(" , ", ["a"], what="arm")


def test_resolve_suite_paths_requires_pack(tmp_path: Path) -> None:
    root = _SCRIPTS.parent
    assert runner.resolve_suite_paths(root, None, ["stress"])["stress"][1] == 3
    with pytest.raises(ValueError, match="pack-dir"):
        runner.resolve_suite_paths(root, None, ["idiom"])
    with pytest.raises(FileNotFoundError):
        runner.resolve_suite_paths(root, tmp_path, ["idiom"])


def test_resolve_adapter_dir_accepts_zip(tmp_path: Path) -> None:
    zpath = tmp_path / "adapter.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("adapter_config.json", "{}")
    assert (runner.resolve_adapter_dir(zpath, tmp_path / "x") / "adapter_config.json").is_file()
    with pytest.raises(FileNotFoundError):
        runner.resolve_adapter_dir(tmp_path / "missing", tmp_path / "x")


def test_run_config_blocks_mixed_inputs(tmp_path: Path) -> None:
    path = tmp_path / "run_config.json"
    runner.check_or_write_run_config(path, {"adapter_sha256": "a"})
    runner.check_or_write_run_config(path, {"adapter_sha256": "a"})
    with pytest.raises(ValueError, match="adapter_sha256"):
        runner.check_or_write_run_config(path, {"adapter_sha256": "b"})


def test_pooled_win_rate_weights_suites_equally() -> None:
    rate, lo, hi = scorer.pooled_win_rate({"small": [80.0, 80.0], "big": [40.0] * 50})
    assert (rate, lo, hi) == (60.0, 60.0, 60.0)
    rate, lo, hi = scorer.pooled_win_rate({"a": [20.0, 80.0, 50.0, 60.0]})
    assert lo < rate < hi
    with pytest.raises(ValueError):
        scorer.pooled_win_rate({"a": []})


class _FakeJudge:
    """Prefers whichever side contains the marker, regardless of position."""

    def decide(self, prompt: str, questions: Any) -> dict[str, Any]:
        del questions
        a_better = prompt.find("GOOD") != -1 and prompt.find("GOOD") < prompt.find("PLAIN")
        probs = {"a_better": 1.0, "b_better": 0.0} if a_better else {"a_better": 0.0, "b_better": 1.0}
        score = {"score": 2.0, "noul": 0.5}
        return {
            "winner": {"probabilities": {**probs, "tie": 0.0}},
            **{
                k: score
                for k in (
                    "idiom_fidelity", "english_fluency", "dialogue_voice", "pronoun_tense_ok",
                    "no_omission_hallucination", "cross_chunk_continuity", "completeness_subtext",
                )
            },
        }


def test_score_run_compares_each_arm_to_its_own_weights(tmp_path: Path) -> None:
    from dataclasses import replace

    from webnovel_tl import dump_jsonl

    suites = runner.resolve_suite_paths(_SCRIPTS.parent, None, ["stress", "continuity"])
    for suite, (path, _) in suites.items():
        doc = load_jsonl(path.read_text(encoding="utf-8"))
        (tmp_path / suite).mkdir()
        for tag, text in (("tuned_base", "PLAIN"), (runner.PRIMARY_ARM, "GOOD")):
            arm = replace(doc, segments=tuple(replace(s, candidate=text) for s in doc.segments))
            (tmp_path / suite / f"{tag}.jsonl").write_text(dump_jsonl(arm), encoding="utf-8")

    report = scorer.score_run(tmp_path, suites, _FakeJudge())
    assert report["arms"] == ["tuned_base", runner.PRIMARY_ARM]
    (row,) = report["pairwise"]
    assert row["primary"] and row["anchor"] == "tuned_base"
    assert row["pooled_win_rate"] == 100.0
    assert row["judged_chunks"] == 6 + 12
    assert "(primary)" in scorer.render_markdown(report)


# ---------------------------------------------------------------------------
# End-to-end on a tiny real PEFT model
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], Path, dict[str, Any]]:
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)

    def _base() -> Any:
        torch.manual_seed(1)
        return transformers.LlamaForCausalLM(
            transformers.LlamaConfig(
                vocab_size=64, hidden_size=16, intermediate_size=16, num_hidden_layers=28,
                num_attention_heads=2, num_key_value_heads=2,
            )
        ).eval()

    seed_model = peft.get_peft_model(
        _base(), peft.LoraConfig(r=2, target_modules=["q_proj", "down_proj"], task_type="CAUSAL_LM")
    )
    for name, p in seed_model.named_parameters():
        if ".lora_B." in name:
            torch.nn.init.normal_(p, std=0.5)
    adapter_dir = tmp_path / "adapter"
    seed_model.save_pretrained(str(adapter_dir))
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["base_model_name_or_path"] = "tiny/base"
    cfg_path.write_text(json.dumps(cfg))

    class _Tok:
        def __call__(self, texts: list[str], **_: Any) -> dict[str, Any]:
            rows = [[1 + (ord(c) % 63) for c in t][:24] for t in texts]
            width = max(map(len, rows))
            return {
                "input_ids": torch.tensor([r + [0] * (width - len(r)) for r in rows]),
                "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]),
            }

    state: dict[str, Any] = {"loads": 0, "logits": []}

    def _load(args: Any) -> tuple[Any, Any, Any, int]:
        state["loads"] += 1
        state["model"] = peft.PeftModel.from_pretrained(_base(), args.adapter).eval()
        return state["model"], _Tok(), torch.float32, 0

    class _Backend:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            with torch.no_grad():
                state["logits"].append(state["model"](torch.tensor([[1, 2, 3]])).logits[0, -1])
            return "\n".join(f"[{i}] line {i}." for i in range(1, 9))

    monkeypatch.setattr(runner, "_bootstrap_environment", lambda: _SCRIPTS.parent)
    monkeypatch.setattr(runner, "_load_model_and_tokenizer", _load)
    monkeypatch.setattr(runner, "_build_greedy_backend", lambda *_: _Backend())

    pairs = [
        ContrastivePair(
            pair_id=f"{sf.value}:{i}", split=split, sub_factor=sf, source="t", raw_ko=f"문장 {sf.value} {i}",
            bad_en=f"It is thing number {i} of {sf.value}.", good_en=f"That's {sf.value} item {i}, sure.",
        )
        for sf in SubFactor
        for i, split in enumerate([ContrastiveSplit.PROBE_TRAIN] * 5 + [ContrastiveSplit.PROBE_EVAL] * 2)
    ]
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(dump_contrastive_jsonl(pairs), encoding="utf-8")
    out = tmp_path / "out"
    argv = [
        "--model", "tiny/base", "--adapter", str(adapter_dir), "--pairs-jsonl", str(pairs_path),
        "--suites", "stress", "--output-dir", str(out),
    ]
    return argv, out, state


def test_runner_end_to_end_switches_weights_steers_and_resumes(tiny_run: Any) -> None:
    import torch

    argv, out, state = tiny_run
    assert runner.main([*argv, "--max-minutes", "0"]) == 0  # fits directions, then pauses
    assert not (out / "stress").exists()
    assert runner.main(argv) == 0
    assert {p.stem for p in (out / "stress").glob("*.jsonl")} == {a.tag for a in runner.ARMS}

    # 24 Stress segments / 8 per chunk = 3 calls per arm. All arms must produce distinct logits.
    first = dict(zip([a.tag for a in runner.ARMS], state["logits"][::3], strict=True))
    tags = list(first)
    for i, a in enumerate(tags):
        for b in tags[i + 1 :]:
            assert not torch.allclose(first[a], first[b], atol=1e-6), (a, b)

    with torch.no_grad(), state["model"].disable_adapter():
        plain = state["model"](torch.tensor([[1, 2, 3]])).logits[0, -1]
    assert torch.allclose(first["untuned_base"], plain)

    geometry = json.loads((out / "direction_geometry.json").read_text())
    assert all(-1.0 <= c < 0.9999 for c in geometry["cosine_untuned_vs_tuned"].values())

    loads = state["loads"]
    assert runner.main(argv) == 0  # nothing left: must not reload the model
    assert state["loads"] == loads


def test_verify_adapter_loaded_rejects_untrained_lora(tiny_run: Any) -> None:
    import torch

    argv, _, state = tiny_run
    assert runner.main([*argv, "--max-minutes", "0"]) == 0
    adapter_dir = Path(argv[3])
    assert runner.verify_adapter_loaded(state["model"], adapter_dir) == 56
    with torch.no_grad():
        for name, p in state["model"].named_parameters():
            if ".lora_B." in name:
                p.zero_()
    with pytest.raises(RuntimeError, match="0 loaded"):
        runner.verify_adapter_loaded(state["model"], adapter_dir)


def test_runner_rejects_adapter_for_another_base(tiny_run: Any) -> None:
    argv, _, _ = tiny_run
    with pytest.raises(ValueError, match="tiny/base"):
        runner.main([*argv, "--model", "other/base"])
