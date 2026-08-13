from __future__ import annotations

import py_compile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_python_sources_compile() -> None:
    paths = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    assert paths
    for path in paths:
        py_compile.compile(str(path), doraise=True)


def test_required_scripts_are_present() -> None:
    scripts = {path.name for path in (ROOT / "scripts").glob("*.py")}
    assert {
        "train_tokenizer.py",
        "initialize_model.py",
        "train.py",
        "infer.py",
        "model_summary.py",
        "smoke_train.py",
        "eval_smoke.py",
        "prepare_mm_sample.py",
    }.issubset(scripts)


def test_model_design_matches_current_architecture_terms() -> None:
    design = (ROOT / "docs" / "model-design.md").read_text(encoding="utf-8")
    assert "block-local RoPE" in design
    assert "Segment Slots" in design
    assert "Token Block Retrieval" in design
    assert "Recurrent Memory" in design
    assert "不存在 retrieve token" in design
    assert "单一全局绝对 position embedding" in design


def test_model_source_declares_transformers_compatibility() -> None:
    modeling = (ROOT / "src" / "ling_model" / "modeling_ling.py").read_text(encoding="utf-8")
    config = (ROOT / "src" / "ling_model" / "configuration_ling.py").read_text(encoding="utf-8")
    assert "PreTrainedModel" in modeling
    assert "CausalLMOutputWithPast" in modeling
    assert "AutoModelForCausalLM.register" in modeling
    assert "PretrainedConfig" in config
    assert "model_type = \"ling\"" in config
    assert "Token Block Retrieval" in modeling or "token_block_retrieval" in modeling
    assert "LingRecurrentMemory" in modeling
    assert "retrieval_distance" in modeling or "distance_bias" in modeling
    assert "action_head" not in modeling or "Unified text stream head" in modeling
    assert "image_head" in modeling
    assert "audio_head" in modeling
    assert "image_flow" in modeling
    assert "LingVideoProjector" in modeling
    assert "LingRuntimeCache" in modeling or "runtime_cache" in modeling
    assert (ROOT / "src" / "ling_model" / "image_codec.py").exists()
    assert (ROOT / "src" / "ling_model" / "flow_matching.py").exists()
    assert (ROOT / "src" / "ling_model" / "perceptual.py").exists()
    assert (ROOT / "src" / "ling_model" / "long_context.py").exists()
    assert (ROOT / "src" / "ling_model" / "agent.py").exists()
    assert (ROOT / "src" / "ling_model" / "dataset.py").exists()
    assert (ROOT / "docs" / "data-layout.md").exists()
    codec = (ROOT / "src" / "ling_model" / "image_codec.py").read_text(encoding="utf-8")
    assert "LingAudioCodec" in codec
    assert "patch_embed" in codec
    flow = (ROOT / "src" / "ling_model" / "flow_matching.py").read_text(encoding="utf-8")
    assert "CondVelocityNet" in flow and "euler_sample" in flow
    assert "SpatialCondDiT" in flow
    perc = (ROOT / "src" / "ling_model" / "perceptual.py").read_text(encoding="utf-8")
    assert "image_reconstruction_loss" in perc
    assert "LingLPIPS" in perc
    ds = (ROOT / "src" / "ling_model" / "dataset.py").read_text(encoding="utf-8")
    assert "max_side" in ds and "_stack_images" in ds
    codec = (ROOT / "src" / "ling_model" / "image_codec.py").read_text(encoding="utf-8")
    assert "_prepare_images" in codec
    assert "max_side" in codec

