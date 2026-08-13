from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_v1_and_v2_have_independent_packages():
    assert (ROOT / "src/ling_v1").is_dir()
    assert (ROOT.parent / "v2/src/ling_model").is_dir()
    assert not (ROOT / "src/ling_model").exists()


def test_no_forbidden_model_input_fields_in_data_code():
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in (ROOT / "src/ling_v1/data").rglob("*.py")
    )
    for forbidden in ("target_geometry", "knownness", '"mask"', "task_mode"):
        assert forbidden not in source


def test_every_stage_uses_same_training_entrypoint():
    source = (ROOT / "src/ling_v1/cli/train.py").read_text(encoding="utf-8")
    assert 'choices=["vae", "base", "sft"]' in source
    assert "LingImageDataset" not in source  # lifecycle belongs to the shared Trainer
