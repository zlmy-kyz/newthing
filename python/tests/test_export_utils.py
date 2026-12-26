from pathlib import Path

import numpy as np
from scipy.special import softmax

from newthing_lab import export_tensor_bundle, load_tensor_bundle


def test_tensor_bundle_roundtrip(tmp_path: Path) -> None:
    conv1_w = np.arange(8 * 1 * 5 * 5, dtype=np.float32).reshape(8, 1, 5, 5) / 100.0
    fc_b = np.linspace(-1.0, 1.0, 10, dtype=np.float32)

    manifest_path, bin_path = export_tensor_bundle(
        {"conv1.weight": conv1_w, "fc.bias": fc_b},
        tmp_path / "demo-model",
        metadata={"architecture": "demo-cnn", "params": int(conv1_w.size + fc_b.size)},
    )

    assert manifest_path.exists()
    assert bin_path.exists()

    loaded, meta = load_tensor_bundle(tmp_path / "demo-model")
    assert meta["architecture"] == "demo-cnn"
    assert np.allclose(loaded["conv1.weight"], conv1_w)
    assert np.allclose(loaded["fc.bias"], fc_b)


def test_scipy_softmax_sanity() -> None:
    probs = softmax(np.array([0.0, 2.0, 0.0], dtype=np.float32))
    assert np.isclose(probs.sum(), 1.0)
    assert int(np.argmax(probs)) == 1
