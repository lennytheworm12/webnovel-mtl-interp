"""Unit tests for xray_eval anti-BS validation, interp CLI parsing, and HTML demo rendering."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from webnovel_tl.interp import XRayDocument, XRayToken
from webnovel_tl.sae import (
    SAEFeatureCatalog,
    SAEFeatureExample,
    SAEFeatureSummary,
    SAETrainingReport,
    TopKSAEConfig,
)
from webnovel_tl.xray_eval import (
    compute_pearson_r,
    find_deterministic_error_spans,
    validate_xray_documents,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import render_xray_demo as demo_renderer  # noqa: E402
import run_interp_colab as interp_runner  # noqa: E402


def test_find_deterministic_error_spans_covers_key_translationese_patterns() -> None:
    text = (
        'Shiver! Mr. Seo held inner power (內功) and return (regression), so. '
        "This was a testament to his Du-ya."
    )
    spans = find_deterministic_error_spans(
        text,
        raw_ko="서 할아버지께서 회귀(回歸)를 말씀하셨다.",
    )
    kinds = {sp.kind for sp in spans}
    assert "literal_sfx" in kinds
    assert "elder_honorific_downgrade" in kinds
    assert "untranslated_cjk" in kinds
    assert "hanja_paren_leak" in kinds
    assert "dangling_conjunction" in kinds
    assert "slop_phrase" in kinds
    assert "romanized_sfx" in kinds


def test_validate_xray_documents_detects_error_span_auroc_and_confounders() -> None:
    text = "Shiver! The quiet courtyard turned cold, so."
    # Construct tokens where error tokens ("Shiver!", ", so.") carry high stiffness (+2.0)
    # and clean narrative tokens carry negative stiffness (-1.0).
    raw_specs = [
        ("Shiver!", 0, 7, 2.2),
        ("The", 8, 11, -1.1),
        ("quiet", 12, 17, -0.8),
        ("courtyard", 18, 27, -1.3),
        ("turned", 28, 34, -0.9),
        ("cold", 35, 39, -1.0),
        (", so.", 39, 44, 1.9),
    ]
    tokens = tuple(
        XRayToken(
            index=i,
            token_id=i + 1,
            text=txt,
            char_start=c0,
            char_end=c1,
            raw_score=-stiff,
            z_score=-stiff,
            stiffness=stiff,
        )
        for i, (txt, c0, c1, stiff) in enumerate(raw_specs)
    )
    doc = XRayDocument(
        doc_id="stress_001",
        model_id="google/gemma-4-E4B-it",
        layer_index=14,
        direction_label="overall_caa",
        text=text,
        tokens=tokens,
        mean_stiffness=-0.14,
        max_stiffness=2.2,
        p90_stiffness=2.2,
    )
    report = validate_xray_documents([doc])
    assert report.error_token_count == 2
    assert report.clean_token_count == 5
    assert report.error_span_auroc == pytest.approx(1.0, abs=1e-6)
    assert report.stiffness_lift is not None and report.stiffness_lift > 2.5
    assert -1.0 <= report.corr_token_char_len <= 1.0
    assert -1.0 <= report.corr_is_punctuation <= 1.0
    assert -1.0 <= report.corr_log_token_freq <= 1.0
    md = report.render_markdown()
    assert "Error-Span Token AUROC" in md
    assert "literal_sfx" in md


def test_compute_pearson_r_exact_and_zero_variance() -> None:
    assert compute_pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0, abs=1e-9)
    assert compute_pearson_r([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == pytest.approx(-1.0, abs=1e-9)
    assert compute_pearson_r([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0


def test_interp_colab_cli_grid_and_ood_parsers() -> None:
    specs = interp_runner.parse_steering_grid("add:-0.12,add:0.0,add:0.08,ablate:1.0,random:0.08")
    assert [s.tag for s in specs] == [
        "add_neg0p12",
        "add_0",
        "add_pos0p08",
        "ablate_pos1",
        "random_pos0p08",
    ]
    with pytest.raises(ValueError, match="ablate requires alpha >= 0"):
        interp_runner.parse_steering_grid("ablate:-0.5")
    with pytest.raises(ValueError, match="KIND:ALPHA"):
        interp_runner.parse_steering_grid("bad_spec")

    lbl, bad_p, good_p = interp_runner.parse_ood_pair_spec("wmt=a.jsonl::b.jsonl")
    assert (lbl, bad_p, good_p) == ("wmt", Path("a.jsonl"), Path("b.jsonl"))


def test_render_xray_demo_html_self_contained_and_escaped() -> None:
    xdoc = XRayDocument(
        doc_id="demo_1",
        model_id="google/gemma-4-E4B-it",
        layer_index=14,
        direction_label="overall_caa",
        text="Shiver! </script> Senior Sister drew her blade.",
        tokens=(
            XRayToken(0, 1, "Shiver!", 0, 7, -1.8, -1.8, 1.8),
            XRayToken(1, 2, "</script>", 8, 17, -0.2, -0.2, 0.2),
            XRayToken(2, 3, "Senior Sister", 18, 31, 1.4, 1.4, -1.4),
        ),
        mean_stiffness=0.2,
        max_stiffness=1.8,
        p90_stiffness=1.8,
    )
    probe_sweep = {
        "layers": [
            {"layer": 0, "caa_eval_auroc": 0.55, "selection_auroc": 0.58},
            {"layer": 1, "caa_eval_auroc": 0.89, "selection_auroc": 0.93},
            {"layer": 2, "caa_eval_auroc": 0.84, "selection_auroc": 0.86},
        ],
        "subfactor_cosine_matrix": {
            "idiom_calque": {"idiom_calque": 1.0, "dialogue_honorific": 0.42},
            "dialogue_honorific": {"idiom_calque": 0.42, "dialogue_honorific": 1.0},
        },
    }
    gallery = [
        {
            "id": "g1",
            "title": "Stress #8: Senior Sister",
            "raw_ko": "백서연 사저가 앞으로 나섰다.",
            "rough_mtl": "Senior Sister stepped forward and checked his tassel.",
            "steps": [
                {"label": "alpha=-0.12", "text": "Stiff output.", "metrics": {"Judge": 41.2}},
                {"label": "alpha=+0.08", "text": "Natural output.", "metrics": {"Judge": 68.5}},
            ],
        }
    ]
    sae_cat = SAEFeatureCatalog(
        model_id="google/gemma-4-E4B-it",
        layer_index=14,
        training=SAETrainingReport(
            config=TopKSAEConfig(d_in=8, expansion_factor=4, k=4),
            num_tokens=1000,
            epochs=5,
            steps=20,
            initial_mse=0.5,
            final_mse=0.05,
            explained_variance=0.9,
            mean_l0=4.0,
            dead_latent_fraction=0.03,
        ),
        features=(
            SAEFeatureSummary(
                feature_id=3,
                polarity="stiff_mtl",
                cohens_d=1.45,
                mean_bad=2.1,
                mean_good=0.2,
                fire_rate_bad=0.72,
                fire_rate_good=0.08,
                examples=(SAEFeatureExample("d1", "Shiver!", "[[Shiver!]] Cold wind.", 3.4),),
            ),
        ),
    )

    xray_groups = [
        {
            "id": "pair_demo",
            "title": "Demo Before vs. After",
            "raw_ko": "오싹! 고요하던 안마당에 한기가 스며들었다.",
            "note": "Check Shiver! turning green.",
            "cards": [
                {"badge": "Before · Raw Rough MTL", "badge_kind": "mtl", "doc_id": "demo_1"},
            ],
        }
    ]
    from webnovel_tl.neurons import NeuronPoleCatalog, NeuronPoleSummary, SparseEvalPoint

    ncat = NeuronPoleCatalog(
        model_id="google/gemma-4-E4B-it",
        layer_index=11,
        mlp_dim=64,
        num_train_tokens_bad=100,
        num_train_tokens_good=100,
        poles=(
            NeuronPoleSummary(
                neuron_id=5,
                sign=1,
                polarity="stiff_mtl",
                cohens_d=0.42,
                mean_bad=1.2,
                mean_good=0.4,
                std_all=0.5,
                fire_rate_bad=0.5,
                fire_rate_good=0.2,
                p90=0.9,
                p95=1.3,
                p99=2.1,
                max_act=3.4,
                caa_cosine=-0.12,
                top_promoted_tokens=("(", "內"),
            ),
        ),
        sparse_eval_curve=(
            SparseEvalPoint(top_k=32, eval_auroc_full=0.73, eval_auroc_tail_p95=0.69, eval_auroc_tail_p99=0.65, ood_auroc_full=0.66),
        ),
    )
    from webnovel_tl.circuits import CircuitAttributionReport, HeadAttribution, LayerComponentAttribution

    crep = CircuitAttributionReport(
        model_id="google/gemma-4-E4B-it",
        target_layer=1,
        direction_label="overall_caa",
        comparison_kind="contrastive_eval",
        num_layers=2,
        num_examples=80,
        layers=(
            LayerComponentAttribution(0, attn_contrib=0.4, mlp_contrib=1.2),
            LayerComponentAttribution(1, attn_contrib=0.8, mlp_contrib=2.4),
        ),
        heads=(HeadAttribution(1, 4, contrib=0.5),),
    )
    rendered = demo_renderer.render_xray_demo_html(
        title="Translationese <X-Ray> Demo",
        xray_docs=[xdoc],
        xray_groups=xray_groups,
        alpha_gallery=gallery,
        probe_sweep=probe_sweep,
        sae_catalog=sae_cat,
        neuron_catalogs=[ncat],
        tail_kl_reports=[{"layer_index": 11, "top_k": 32, "kl_bad_p99_fraction": 0.287, "kl_bad_p95_fraction": 0.628, "kl_bad_full": 0.031, "kl_bad_random_full": 0.021}],
        circuit_reports=[crep],
    )
    assert "<!DOCTYPE html>" in rendered
    assert "Translationese &lt;X-Ray&gt; Demo" in rendered
    # Raw </script> inside embedded JSON must be safely escaped to \u003c/script\u003e.
    assert "</script> Senior Sister" not in rendered
    assert "\\u003c/script\\u003e" in rendered
    assert 'class="auroc-svg"' in rendered
    assert 'id="alpha-slider"' in rendered
    assert 'id="sae-section"' in rendered
    assert 'id="neuron-section"' in rendered
    assert 'id="circuit-section"' in rendered
    assert 'id="xray-grid"' in rendered
    assert 'class="how-box"' in rendered
    assert "Before · Raw Rough MTL" in rendered
    assert "hl-bad" in rendered
