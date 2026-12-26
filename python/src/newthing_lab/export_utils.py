"""Utilities for packing named float32 tensors into browser-friendly binary + JSON bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def export_tensor_bundle(
    tensors: dict[str, np.ndarray],
    output_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Export float32 tensors into ``weights.bin`` and ``manifest.json`` for browser loading."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    bin_path = target / "weights.bin"
    manifest_path = target / "manifest.json"

    tensor_entries: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    byte_offset = 0

    for name, array in tensors.items():
        arr = np.ascontiguousarray(array, dtype="<f4")
        raw = arr.tobytes()
        tensor_entries[name] = {
            "shape": list(arr.shape),
            "dtype": "float32",
            "byteOffset": byte_offset,
            "byteLength": len(raw),
            "length": int(arr.size),
        }
        chunks.append(raw)
        byte_offset += len(raw)

    bin_path.write_bytes(b"".join(chunks))

    manifest = {
        "format": "newthing-tensor-bundle-v1",
        "endianness": "little",
        "totalBytes": byte_offset,
        "metadata": metadata or {},
        "tensors": tensor_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path, bin_path


def load_tensor_bundle(bundle_dir: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load a tensor bundle previously written by :func:`export_tensor_bundle`."""
    source = Path(bundle_dir)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    raw = (source / "weights.bin").read_bytes()

    tensors: dict[str, np.ndarray] = {}
    for name, spec in manifest["tensors"].items():
        start = spec["byteOffset"]
        end = start + spec["byteLength"]
        arr = np.frombuffer(raw[start:end], dtype="<f4").reshape(spec["shape"]).copy()
        tensors[name] = arr

    return tensors, manifest.get("metadata", {})
