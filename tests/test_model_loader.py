"""Tests for model loader — no GPU required."""
import pytest


def test_invalid_model_name():
    """Unknown names raise ValueError before any model library is imported."""
    from src.model_loader import load_model
    with pytest.raises(ValueError, match="Unknown model"):
        load_model("nonexistent-model-xyz")


def test_old_alias_still_resolves():
    from src.model_loader import resolve_model_name
    assert resolve_model_name("llava-1.5-7b") == "llava-1.6-mistral-7b"
    assert resolve_model_name("paligemma-3b") == "paligemma-3b"


def test_config_has_models():
    """Model configs should be defined."""
    from src.config import MODEL_CONFIGS
    assert "paligemma-3b" in MODEL_CONFIGS
    assert "llava-1.6-mistral-7b" in MODEL_CONFIGS
    assert MODEL_CONFIGS["llava-1.6-mistral-7b"]["model_id"] == "llava-hf/llava-v1.6-mistral-7b-hf"
    for name, cfg in MODEL_CONFIGS.items():
        assert "model_id" in cfg
        assert "min_vram_gb" in cfg
