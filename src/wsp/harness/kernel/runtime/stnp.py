"""Minimal safetensors + bfloat16 helpers on numpy only (no torch). Shared by the harness core and the sandboxed kernel
worker, so it must stay
stdlib + numpy. bfloat16 is handled as its uint16 bit pattern; float32 values are rounded to nearest-even like torch's
cast."""

from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

from typing import Any


def read_header(path: str) -> tuple[dict[str, Any], int]:
    """Parse the safetensors header of `path`."""
    with open(path, "rb") as file:
        header_length = struct.unpack("<Q", file.read(8))[0]
        return json.loads(file.read(header_length)), 8 + header_length


def shapes(path: str) -> dict[str, tuple[int, ...]]:
    """Tensor name to shape for the file at `path`."""
    header, _ = read_header(path)
    return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}


def bf16_bits(array: np.ndarray) -> np.ndarray:
    """float32 array -> uint16 bfloat16 bit patterns (round to nearest even). Inputs must be finite."""
    bits32 = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
    return (((bits32 + 0x7FFF + ((bits32 >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


def bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Widen bf16 bit patterns (uint16) to float32."""
    return (np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_round(array: np.ndarray) -> np.ndarray:
    """float32 array rounded to bfloat16 precision (still float32)."""
    return bits_to_f32(bf16_bits(array))


def sha256_bits(bits: np.ndarray) -> str:
    """SHA-256 of the bf16 bit patterns, as the authors' manifests record."""
    return hashlib.sha256(np.ascontiguousarray(bits, dtype=np.uint16).tobytes()).hexdigest()


def load_f32(path: str, name: str) -> np.ndarray:
    """Read tensor `name` from the safetensors file at `path` as float32."""
    header, data_start = read_header(path)
    entry = header[name]
    start, end = entry["data_offsets"]
    raw = np.fromfile(path, dtype=np.uint8, count=end - start, offset=data_start + start)
    shape = tuple(entry["shape"])
    if entry["dtype"] == "BF16":
        return bits_to_f32(raw.view(np.uint16)).reshape(shape)
    if entry["dtype"] == "F32":
        return raw.view(np.float32).reshape(shape).copy()
    if entry["dtype"] == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(shape)
    raise ValueError(f"unsupported dtype {entry['dtype']} for {name}")


def save_bf16(path: str, tensors: dict[str, np.ndarray]) -> None:
    """Write {name: float32 array} as a BF16 safetensors file (used by tests and for building edited checkpoints)."""
    header, blobs, position = {}, [], 0
    for name, array in tensors.items():
        blob = bf16_bits(array).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(np.shape(array)),
            "data_offsets": [position, position + len(blob)],
        }
        blobs.append(blob)
        position += len(blob)
    header_bytes = json.dumps(header).encode()
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
    with open(path, "wb") as file:
        file.write(struct.pack("<Q", len(header_bytes)))
        file.write(header_bytes)
        for blob in blobs:
            file.write(blob)
