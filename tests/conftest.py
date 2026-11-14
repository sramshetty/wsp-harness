"""Shared fixtures: the frozen arithmetic data is regenerated for the tests when the repository does not hold it."""

import os

import pytest

from wsp.synth import data as synth_data


@pytest.fixture(scope="session", autouse=True)
def frozen_arithmetic_data(tmp_path_factory):
    """Use results/synth when it has version v1, otherwise freeze v1 into a temporary folder (the generator is
    deterministic) and check it against the pinned SHA-256."""
    if os.path.exists(os.path.join(synth_data.ROOT, "v1", "manifest.json")):
        yield
        return
    root = str(tmp_path_factory.mktemp("synth"))
    synth_data.freeze("v1", seed=0, root=root, notes="regenerated for the tests")
    synth_data.check_frozen("v1", root)
    original, synth_data.ROOT = synth_data.ROOT, root
    yield
    synth_data.ROOT = original
