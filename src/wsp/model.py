"""Model loading, pinned so every run uses the same weights as the authors. Notebooks call these; they hold no logic."""

from __future__ import annotations

from typing import Any

MODEL_ID = "google/gemma-3-270m-it"
REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"  # the revision the authors used


def ensure_model() -> str:
    """Download (or find in HF_HOME) the pinned snapshot; returns its local directory. The model is gated: accept the
    license on its Hugging Face page and run `hf auth login` once."""
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def load_tokenizer() -> Any:
    """The pinned model's tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(ensure_model())


def load_model(device: str = "cuda", dtype: str = "bfloat16", model_dir: str | None = None) -> Any:
    """The pinned model (or the checkpoint in `model_dir`) on `device`, in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir or ensure_model(), dtype=getattr(torch, dtype))
    return model.to(device).eval()  # type: ignore[arg-type]  # `device` is a string, which torch accepts
