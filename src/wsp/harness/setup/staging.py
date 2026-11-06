"""Staging the model for the sandbox."""

from __future__ import annotations

import os
import shutil


def stage_model(run_dir: str, model_dir: str) -> str:
    """The sandbox sees only the weights file, as a real file: a Hugging Face cache stores it as a symlink into a
    blobs/ directory that is not mounted. Returns the staged directory (a hard link, or a copy across filesystems)."""
    stage_dir = os.path.join(run_dir, "model")
    os.makedirs(stage_dir, exist_ok=True)
    destination = os.path.join(stage_dir, "model.safetensors")
    source = os.path.realpath(os.path.join(model_dir, "model.safetensors"))
    if not os.path.exists(destination):
        try:
            os.link(source, destination)  # same filesystem: no copy
        except OSError:
            shutil.copyfile(source, destination)
    return stage_dir
