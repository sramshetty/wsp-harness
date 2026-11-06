import numpy as np
import pytest

from fakes import FakeService

from wsp.harness.kernel.runtime import stnp
from wsp.harness.setup import build_run

SHAPES = {
    "model.embed_tokens.weight": (8, 4),
    "model.norm.weight": (4,),
    "model.layers.0.mlp.down_proj.weight": (4, 6),
    "model.layers.0.self_attn.o_proj.weight": (4, 4),
    "model.layers.1.mlp.down_proj.weight": (4, 6),
}


@pytest.fixture
def model_dir(tmp_path):
    """A tiny bfloat16 'model' with Gemma-style tensor names."""
    rng = np.random.default_rng(0)
    model_path = tmp_path / "model"
    model_path.mkdir()
    stnp.save_bf16(
        str(model_path / "model.safetensors"),
        {tensor_name: rng.normal(size=shape).astype(np.float32) for tensor_name, shape in SHAPES.items()},
    )
    return str(model_path)


@pytest.fixture
def run_context(tmp_path, model_dir):
    """A run with the fake service, a budget of 2 passes and one practice id; closed after the test."""
    (tmp_path / "data").mkdir(exist_ok=True)
    context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=2,
        dev_ids=["d1"],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )
    yield context
    context.close()
