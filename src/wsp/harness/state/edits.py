"""The edit store and the `save_edit` guard: the authors' edit rules enforced in code, with a hash chain over every
change.

Refused: the final norm, the embedding/output matrix, a whole tensor multiplied by a constant, an unknown name, a
changed
shape, non-finite values. Edits are stored rounded to bfloat16. The authoritative state lives here, outside the
sandboxed
kernel, which only reads exported files and proposes edits through the parent. Hashes follow the authors' convention:
SHA-256 of a tensor's bfloat16 bit pattern; `state_hash` covers all current edits."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from wsp.harness.kernel.runtime import stnp
from wsp.harness.state import specs

from collections.abc import Callable, Mapping
from typing import Any, Protocol
from wsp.types import Json

FORBIDDEN = {
    "model.norm.weight": "the final norm",
    "model.embed_tokens.weight": "the embedding / output matrix (tied)",
    "lm_head.weight": "the output matrix (tied to the embedding)",
}
MAX_LORA_RANK = 256
EMPTY_STATE = hashlib.sha256(b"").hexdigest()


class EditRefused(ValueError):
    """Raised by save_edit; the message is what the agent sees."""


class BaseWeights:
    """Read-only view of the unedited model's tensors."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.shapes = stnp.shapes(path)  # name -> shape

    def names(self) -> list[str]:
        """All tensor names."""
        return sorted(self.shapes)

    def shape(self, name: str) -> tuple[int, ...]:
        """Shape of tensor `name`."""
        return self.shapes[name]

    def f32(self, name: str) -> np.ndarray:
        """Tensor `name` as float32."""
        return stnp.load_f32(self.path, name)


def is_scalar_multiple(base: np.ndarray, edit: np.ndarray, rtol: float = 0.012) -> bool:
    """True when `edit` equals c * `base` for a single constant c != 1 (within bfloat16 rounding), i.e. a whole-tensor
    rescale.

    Args:
        base: original tensor.
        edit: proposed tensor.
        rtol: per-entry tolerance, sized for bfloat16 rounding.
    """
    original, edited = base.astype(np.float64).ravel(), edit.astype(np.float64).ravel()
    denom = float(original @ original)
    if denom == 0.0:
        return False
    scale = float(edited @ original) / denom
    if abs(scale - 1.0) < 1e-3:
        return False
    return bool(np.all(np.abs(edited - scale * original) <= rtol * np.abs(scale * original) + 1e-12))


class EditView(Protocol):
    """The read-only view of the current edits that a forward-pass service needs (an EditStore or an exported edit)."""

    edits: dict[str, np.ndarray]

    def edited(self) -> list[str]:
        """Names of the edited tensors."""
        ...


class EditStore:
    """The agent's proposed edits, with the guard that accepts or refuses each one."""

    def __init__(self, base: BaseWeights, edits_dir: str, protected: Mapping[str, str] | None = None) -> None:
        """Args:
        base: the unedited weights.
        edits_dir: where the kernel's read-only mirror and the hash chain live.
        protected: tensor names that may not be edited, with the reason (default: the Gemma names, `FORBIDDEN`)."""
        self.base, self.dir = base, edits_dir
        self.protected = dict(FORBIDDEN if protected is None else protected)
        os.makedirs(edits_dir, exist_ok=True)
        self.edits: dict[str, np.ndarray] = {}  # name -> float32 array (bfloat16-rounded)
        self._bits: dict[str, np.ndarray] = {}  # name -> uint16 bits
        self.seq = 0
        self._chain = os.path.join(edits_dir, "chain.jsonl")

    # -- state
    def state_hash(self) -> str:
        """Hash of the current edit state."""
        if not self._bits:
            return EMPTY_STATE
        return hashlib.sha256(
            "".join(f"{name}:{stnp.sha256_bits(bits)}\n" for name, bits in sorted(self._bits.items())).encode()
        ).hexdigest()

    def edited(self) -> list[str]:
        """Names of the edited tensors, sorted."""
        return sorted(self.edits)

    def load(self, name: str) -> np.ndarray:
        """Tensor `name` as float32, with its edit applied."""
        return self.edits[name].copy() if name in self.edits else self.base.f32(name)

    # -- changes
    def _log(self, action: str, name: str, digest: str | None) -> Json:
        self.seq += 1
        record = {
            "seq": self.seq,
            "action": action,
            "name": name,
            "edited_sha256": digest,
            "state_hash": self.state_hash(),
        }
        with open(self._chain, "a") as file:
            file.write(json.dumps(record) + "\n")
        return record

    def _export(self, name: str) -> None:
        """Mirror the current edit into the directory the sandboxed kernel reads (read-only there)."""
        file_path = os.path.join(self.dir, name + ".npy")
        if name in self.edits:
            np.save(file_path, self.edits[name])
        elif os.path.exists(file_path):
            os.remove(file_path)

    def check(self, name: str, tensor: Any) -> np.ndarray:
        """Apply the guard to a proposed value of `name` and return its bfloat16 bits; changes nothing.

        Raises:
            EditRefused: a protected or unknown tensor, a changed shape, non-finite values, or the whole original
                tensor multiplied by a constant.
        """
        if name in self.protected:
            raise EditRefused(f"save_edit refused: {name} is {self.protected[name]}; edits to it are not allowed")
        if name not in self.base.names():
            raise EditRefused(
                f"save_edit refused: unknown tensor name {name!r} (only the model's own tensors can change)"
            )
        edit_array = np.asarray(tensor)
        if tuple(edit_array.shape) != tuple(self.base.shape(name)):
            raise EditRefused(
                f"save_edit refused: shape {tuple(edit_array.shape)} != {tuple(self.base.shape(name))} for {name}; "
                "shapes "
                "cannot change"
            )
        edit_array = edit_array.astype(np.float32)
        if not np.all(np.isfinite(edit_array)):
            raise EditRefused(f"save_edit refused: {name} contains NaN or infinite values")
        bits = stnp.bf16_bits(edit_array)
        base_bits = stnp.bf16_bits(self.base.f32(name))
        if is_scalar_multiple(stnp.bits_to_f32(base_bits), stnp.bits_to_f32(bits)):
            raise EditRefused(
                f"save_edit refused: {name} is the whole original tensor multiplied by a constant; change specific "
                "entries, rows, columns or heads instead"
            )
        return bits

    def _store(self, name: str, bits: np.ndarray, base_bits: np.ndarray) -> Json:
        """Store checked bits as the edit of `name`, or drop its edit when they equal the original's `base_bits`."""
        if not (bits != base_bits).any():
            state = self.drop_edit(name)["state_hash"] if name in self.edits else self.state_hash()
            return {"name": name, "changed_entries": 0, "state_hash": state}
        self.edits[name], self._bits[name] = stnp.bits_to_f32(bits), bits
        self._export(name)
        record = self._log("save", name, stnp.sha256_bits(bits))
        return {"name": name, "changed_entries": int((bits != base_bits).sum()), "state_hash": record["state_hash"]}

    def save_edit(self, name: str, tensor: Any) -> Json:
        """Guard and store an edit of `name`; raises if refused."""
        bits = self.check(name, tensor)
        base_bits = stnp.bf16_bits(self.base.f32(name))
        if np.array_equal(bits, base_bits):
            if name in self.edits:
                self.drop_edit(name)
            raise EditRefused(
                f"save_edit: {name} is identical to the original (nothing stored; any earlier edit of it was dropped)"
            )
        return self._store(name, bits, base_bits)

    def realize_spec(
        self, spec: Any, load_original: Callable[[str], np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        """The tensors a sparse edit spec (`state.specs`) makes on top of the current edit, guarded and rounded to
        bfloat16 as they would be stored; tensors it leaves unchanged are left out. Both `screen` and `save_spec` go
        through here, so the weights measured are the weights saved.

        Args:
            spec: the spec, as the agent wrote it.
            load_original: name -> the unedited tensor (default: read from the checkpoint; `screen` passes a cache).

        Raises:
            EditRefused: a malformed spec, a protected tensor (refused before loading), or a tensor the guard refuses.
        """
        original = load_original or self.base.f32
        try:
            positions = specs.flat_positions(spec, self.base.shapes)
        except specs.SpecError as error:
            raise EditRefused(f"spec refused: {error}") from None
        protected = sorted(set(positions) & set(self.protected))
        if protected:
            raise EditRefused(
                f"spec refused: {protected[0]} is {self.protected[protected[0]]}; edits to it are not allowed"
            )

        def current(name: str) -> np.ndarray:
            return self.edits[name] if name in self.edits else original(name)

        changed = {}
        for name, tensor in specs.realize(positions, current, original).items():
            bits = self.check(name, tensor)
            if not np.array_equal(bits, self._bits[name] if name in self._bits else stnp.bf16_bits(original(name))):
                changed[name] = stnp.bits_to_f32(bits)
        return changed

    def save_many(self, tensors: Mapping[str, Any]) -> list[Json]:
        """Guard every tensor, then store them all; none is stored if any is refused by the guard. A tensor equal to
        the original drops its edit."""
        checked = {name: self.check(name, tensor) for name, tensor in sorted(tensors.items())}
        return [self._store(name, bits, stnp.bf16_bits(self.base.f32(name))) for name, bits in checked.items()]

    def save_low_rank(self, name: str, a_factor: Any, b_factor: Any, scale: float = 1.0) -> Json:
        """Guard and store `original + scale * (b_factor @ a_factor)` for the 2-D tensor `name`, replacing any earlier
        edit of it; raises if refused.

        Args:
            name: a 2-D tensor of the model.
            a_factor: [rank, in_features].
            b_factor: [out_features, rank].
            scale: multiplier on the product.

        Returns:
            The save_edit record plus the rank, the relative size of the change and the cosine between the intended
            change and the one that survived rounding to bfloat16 (1 = exact; low when the change is too small).
        """
        if name not in self.base.names() or len(self.base.shape(name)) != 2:
            raise EditRefused(f"low-rank refused: {name!r} is not a 2-D tensor of the model")
        out_features, in_features = self.base.shape(name)
        a_array, b_array = (np.asarray(factor, dtype=np.float32) for factor in (a_factor, b_factor))
        if a_array.ndim != 2 or b_array.ndim != 2 or a_array.shape[0] != b_array.shape[1]:
            raise EditRefused("low-rank refused: a_factor must be [rank, in] and b_factor [out, rank], same rank")
        rank = int(a_array.shape[0])
        if (b_array.shape[0], a_array.shape[1]) != (out_features, in_features):
            raise EditRefused(
                f"low-rank refused: {name} is [{out_features}, {in_features}], so b_factor must be "
                f"[{out_features}, rank] and a_factor [rank, {in_features}]"
            )
        if not 1 <= rank <= MAX_LORA_RANK:
            raise EditRefused(f"low-rank refused: rank must be between 1 and {MAX_LORA_RANK}")
        if not (np.all(np.isfinite(a_array)) and np.all(np.isfinite(b_array)) and np.isfinite(scale)):
            raise EditRefused("low-rank refused: the factors and the scale must be finite")
        base = self.base.f32(name)
        delta = np.float32(scale) * (b_array @ a_array)
        if np.array_equal(stnp.bf16_bits(base + delta), stnp.bf16_bits(base)):
            try:
                self.save_edit(name, base + delta)  # identical to the original: an earlier edit is dropped
            except EditRefused:
                pass
            raise EditRefused(
                f"low-rank refused: the change to {name} is smaller than bfloat16 resolution, so nothing is stored "
                "(any earlier edit of it was dropped)"
            )
        record = self.save_edit(name, base + delta)
        realized = self.edits[name] - base
        norm_product = float(np.linalg.norm(realized) * np.linalg.norm(delta))
        agreement = float((realized * delta).sum() / max(norm_product, 1e-30))
        return {
            **record,
            "rank": rank,
            "relative_change": float(np.linalg.norm(delta) / np.linalg.norm(base)),
            "cosine_with_intended_change": round(agreement, 3),
        }

    def drop_edit(self, name: str) -> Json:
        """Remove the edit of `name`."""
        if name not in self.edits:
            raise EditRefused(f"drop_edit: {name} has no edit")
        del self.edits[name], self._bits[name]
        self._export(name)
        return self._log("drop", name, None)

    def export_final(self, out_dir: str) -> Json:
        """Write the final edit (changed tensors, with hashes) for the evaluator."""
        os.makedirs(out_dir, exist_ok=True)
        manifest: Json = {"state_hash": self.state_hash(), "tensors": []}
        arrays = {}
        for i, (name, bits) in enumerate(sorted(self._bits.items())):
            base_bits = stnp.bf16_bits(self.base.f32(name))
            arrays[f"t{i}"] = bits
            manifest["tensors"].append(
                {
                    "name": name,
                    "key": f"t{i}",
                    "shape": list(bits.shape),
                    "base_sha256": stnp.sha256_bits(base_bits),
                    "edited_sha256": stnp.sha256_bits(bits),
                    "changed_entries": int((bits != base_bits).sum()),
                }
            )
        np.savez(os.path.join(out_dir, "edit.npz"), **arrays)  # type: ignore[arg-type]  # numpy stub quirk
        json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
        return manifest
