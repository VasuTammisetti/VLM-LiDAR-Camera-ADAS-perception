"""
Model loading with 4-bit quantization for low-VRAM GPUs.
"""
import torch

# Canonical names. "llava-1.5-7b" is an older alias of the same LLaVA-1.6-Mistral-7B checkpoint,
# kept so that existing commands keep working.
MODEL_IDS = {
    "llava-1.6-mistral-7b": "llava-hf/llava-v1.6-mistral-7b-hf",
    "paligemma-3b": "google/paligemma-3b-mix-448",
}
ALIASES = {"llava-1.5-7b": "llava-1.6-mistral-7b"}
DEFAULT_MODEL = "llava-1.6-mistral-7b"


def get_device_info():
    """Print GPU info and return available VRAM."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {name} | VRAM: {vram:.1f} GB")
        return vram
    print("No GPU detected. Running on CPU (very slow).")
    return 0


def resolve_model_name(model_name):
    """Canonical model name, accepting the old alias. Raises ValueError for unknown names."""
    name = ALIASES.get(model_name, model_name)
    if name not in MODEL_IDS:
        raise ValueError(f"Unknown model: {model_name}. Use one of {sorted(MODEL_IDS)}")
    return name


def load_model(model_name=DEFAULT_MODEL):
    """
    Load VLM with 4-bit NF4 quantization.

    Args:
        model_name: 'llava-1.6-mistral-7b' (default) or 'paligemma-3b'

    Returns:
        model, processor tuple
    """
    name = resolve_model_name(model_name)  # fail fast, before any heavy import
    from transformers import BitsAndBytesConfig

    get_device_info()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    model_id = MODEL_IDS[name]
    print(f"Loading {model_id} (4-bit)...")

    if name == "llava-1.6-mistral-7b":
        from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

        processor = LlavaNextProcessor.from_pretrained(model_id)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_id, quantization_config=bnb_config, device_map="auto", torch_dtype=torch.float16,
        )
    else:
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_id)
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_id, quantization_config=bnb_config, device_map="auto"
        )

    if torch.cuda.is_available():
        print(f"Model loaded! VRAM used: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
    return model, processor
