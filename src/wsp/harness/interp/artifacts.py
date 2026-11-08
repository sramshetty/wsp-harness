"""Gemma Scope SAEs and transcoders for one model: a manifest, hash verification and a small JumpReLU implementation.

An artifact folder holds, per file set, `config.json` and `params.safetensors` (the layout of the Gemma Scope 2 release)
plus a `manifest.json` listing each entry's kind, layer, width, L0, hook points, SHA-256 hashes and (optionally) the
reconstruction quality measured on the unedited model. `ScopeArtifacts` refuses to open a folder whose files do not
match their hashes, so a run always records exactly what it used. Loading is done here, in a few lines of torch, and
tested against SAELens (the reference loader) so the harness does not depend on it at run time."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

from typing import TYPE_CHECKING
from typing import Any
from wsp.types import Json

if TYPE_CHECKING:
    import torch

MANIFEST = "manifest.json"
KINDS = ("sae", "transcoder")


class ArtifactError(RuntimeError):
    """The artifact folder is missing, malformed or does not match its manifest."""


def sha256_file(path: str) -> str:
    """SHA-256 hex digest of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ScopeEntry:
    """One file set of the manifest."""

    kind: str  # "sae" (reads and rebuilds one site) or "transcoder" (reads an MLP's input, predicts its output)
    layer: int
    width: int
    l0: str  # small | medium | big
    skip: bool  # a transcoder with a linear skip connection
    hook_in: str  # the HF module whose output is read
    hook_out: str  # the HF module whose output is rebuilt or predicted
    directory: str  # relative to the artifact root
    reference: Json | None  # reconstruction quality measured on the unedited model (explained variance, relative error)

    @property
    def label(self) -> str:
        """Short name: kind, layer, width and L0."""
        suffix = "+skip" if self.skip else ""
        return f"{self.kind}{suffix} layer {self.layer} width {self.width} L0 {self.l0}"


class JumpReluScope:
    """A JumpReLU SAE or transcoder: features = pre * (pre > threshold) with pre = x @ w_enc + b_enc, output =
    features @ w_dec + b_dec, plus x @ skip for a skip-transcoder (the `affine_skip_connection` matrix, stored as
    [d_in, d_out])."""

    def __init__(self, entry: ScopeEntry, tensors: dict[str, Any]) -> None:
        self.entry = entry
        self.w_enc, self.w_dec = tensors["w_enc"], tensors["w_dec"]
        self.b_enc, self.b_dec, self.threshold = tensors["b_enc"], tensors["b_dec"], tensors["threshold"]
        self.skip = tensors.get("affine_skip_connection")
        self.width = int(self.w_dec.shape[0])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Feature activations for activations `x` of shape [..., d_in]; most entries are exactly zero."""
        pre = x @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """The output space activation the features stand for (without the skip term)."""
        return features @ self.w_dec + self.b_dec

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """The SAE's rebuild of `x`, or the transcoder's prediction of the MLP output from its input `x`."""
        out = self.decode(self.encode(x))
        return out + x @ self.skip if self.skip is not None else out


class ScopeArtifacts:
    """The verified artifact folder of one model."""

    def __init__(self, root: str, *, verify: bool = True) -> None:
        """Args:
        root: the folder holding manifest.json and the file sets.
        verify: check every file against its recorded SHA-256 (a mismatch raises ArtifactError)."""
        self.root = os.path.abspath(os.path.expanduser(root))
        manifest_path = os.path.join(self.root, MANIFEST)
        if not os.path.exists(manifest_path):
            raise ArtifactError(f"no {MANIFEST} in {self.root}; build it with scripts/fetch_scope.py")
        self.manifest: Json = json.load(open(manifest_path))
        self.model_id: str = self.manifest["model_id"]
        self.entries = [
            ScopeEntry(
                kind=item["kind"],
                layer=item["layer"],
                width=item["width"],
                l0=item["l0"],
                skip=item.get("skip", False),
                hook_in=item["hook_in"],
                hook_out=item["hook_out"],
                directory=item["directory"],
                reference=item.get("reference"),
            )
            for item in self.manifest["entries"]
        ]
        self._hashes = {item["directory"]: item["sha256"] for item in self.manifest["entries"]}
        self._loaded: dict[tuple[str, int, str], JumpReluScope] = {}
        if verify:
            self.verify()

    def verify(self) -> None:
        """Raise ArtifactError if any listed file is missing or its hash differs from the manifest."""
        for directory, hashes in self._hashes.items():
            for name, expected in hashes.items():
                path = os.path.join(self.root, directory, name)
                if not os.path.exists(path):
                    raise ArtifactError(f"missing artifact file {path}")
                if sha256_file(path) != expected:
                    raise ArtifactError(f"{path} does not match the hash in {MANIFEST}")

    def file_hashes(self) -> dict[str, dict[str, str]]:
        """{directory: {file name: SHA-256}} of every file set, as recorded in the manifest."""
        return {directory: dict(hashes) for directory, hashes in self._hashes.items()}

    def available(self, kind: str | None = None) -> list[ScopeEntry]:
        """Entries of one kind (or all), ordered by layer."""
        return sorted((entry for entry in self.entries if kind in (None, entry.kind)), key=lambda e: (e.kind, e.layer))

    def layers(self, kind: str) -> list[int]:
        """Layers that have an entry of this kind."""
        return sorted({entry.layer for entry in self.entries if entry.kind == kind})

    def entry(self, kind: str, layer: int) -> ScopeEntry:
        """The entry of this kind at this layer; ArtifactError if there is none."""
        for candidate in self.entries:
            if candidate.kind == kind and candidate.layer == layer:
                return candidate
        raise ArtifactError(f"no {kind} for layer {layer}; available layers: {self.layers(kind)}")

    def load(self, kind: str, layer: int, device: str = "cpu") -> JumpReluScope:
        """Load (and cache) the SAE or transcoder as float32 tensors on `device`."""
        import torch
        from safetensors.torch import load_file

        entry = self.entry(kind, layer)
        key = (kind, layer, device)
        if key not in self._loaded:
            tensors = load_file(os.path.join(self.root, entry.directory, "params.safetensors"), device=device)
            self._loaded[key] = JumpReluScope(
                entry, {name: tensor.to(torch.float32) for name, tensor in tensors.items()}
            )
        return self._loaded[key]
