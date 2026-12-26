"""Train a 14,538-parameter MNIST CNN and export float32 weights + samples for browser 3D visualization.

Architecture (exact 14,538 parameters):
  Input  : 1 x 28 x 28 (pixel intensity in [0, 1])
  Conv1  : Conv2d(1, 8, kernel_size=5) -> 8 x 24 x 24 + ReLU   (208 params)
  Pool1  : MaxPool2d(2, 2)             -> 8 x 12 x 12          (0 params)
  Conv2  : Conv2d(8, 16, kernel_size=3)-> 16 x 10 x 10 + ReLU  (1,168 params)
  Pool2  : MaxPool2d(2, 2)             -> 16 x 5 x 5 (400)     (0 params)
  FC1    : Linear(400, 32) + ReLU      -> 32                   (12,832 params)
  FC2    : Linear(32, 10)              -> 10                   (330 params)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from newthing_lab import export_tensor_bundle


class MnistSmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=5, stride=1, padding=0)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=0)
        self.fc1 = nn.Linear(16 * 5 * 5, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def evaluate(model: nn.Module, loader: DataLoader[tuple[torch.Tensor, int]], device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))
    return correct / max(total, 1)


def select_representative_samples(
    model: nn.Module,
    test_dataset: datasets.MNIST,
    device: torch.device,
) -> list[dict[str, object]]:
    """Pick one crisp, high-confidence test image for each digit 0..9 with PyTorch reference outputs."""
    model.eval()
    best: dict[int, tuple[float, int, np.ndarray, list[float], list[float]]] = {}

    with torch.no_grad():
        for idx in range(min(len(test_dataset), 2000)):
            img_tensor, label = test_dataset[idx]
            digit = int(label)
            logits = model(img_tensor.unsqueeze(0).to(device)).squeeze(0).cpu()
            probs = torch.softmax(logits, dim=0)
            conf = float(probs[digit].item())

            if int(logits.argmax().item()) != digit:
                continue

            pixels = img_tensor.squeeze(0).numpy().astype(np.float32)
            # Prefer clean, well-inked digits with high confidence
            ink_ratio = float((pixels > 0.25).mean())
            if ink_ratio < 0.06 or ink_ratio > 0.28:
                continue
            score = conf - abs(ink_ratio - 0.14) * 0.05

            prev = best.get(digit)
            if prev is None or score > prev[0]:
                best[digit] = (
                    score,
                    idx,
                    pixels,
                    [round(float(v), 6) for v in logits.tolist()],
                    [round(float(v), 6) for v in probs.tolist()],
                )

    samples: list[dict[str, object]] = []
    for digit in range(10):
        _, idx, pixels, logits_list, probs_list = best[digit]
        # Store quantized 0..255 ints to keep JSON tiny while preserving exact float conversion (v / 255)
        u8_pixels = np.clip(np.round(pixels * 255.0), 0, 255).astype(int).flatten().tolist()
        # Recompute reference logits on the exact u8/255 input so TS tests match PyTorch bit-for-bit
        exact_input = torch.tensor(u8_pixels, dtype=torch.float32).view(1, 1, 28, 28).div_(255.0).to(device)
        with torch.no_grad():
            exact_logits = model(exact_input).squeeze(0).cpu()
            exact_probs = torch.softmax(exact_logits, dim=0)
        samples.append(
            {
                "digit": digit,
                "mnistTestIndex": idx,
                "pixels": u8_pixels,
                "referenceLogits": [round(float(v), 6) for v in exact_logits.tolist()],
                "referenceProbs": [round(float(v), 6) for v in exact_probs.tolist()],
            }
        )
    return samples


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    repo_root = Path(__file__).resolve().parents[3]
    data_dir = repo_root / "python" / "data"
    output_dir = repo_root / "web" / "public" / "models" / "mnist-cnn"

    train_transform = transforms.Compose(
        [
            transforms.RandomAffine(degrees=14, translate=(0.12, 0.12), scale=(0.82, 1.15), shear=6),
            transforms.ToTensor(),
        ]
    )
    test_transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=train_transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    model = MnistSmallCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 14538, f"Expected 14,538 params, got {total_params}"
    print(f"Model parameter count verified: {total_params:,}")

    epochs = 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    t0 = time.perf_counter()
    best_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.size(0)
        scheduler.step()

        train_loss = running_loss / len(train_dataset)
        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | test_acc={test_acc * 100:.2f}%")
        if test_acc >= best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    print(f"Training finished in {elapsed:.1f}s | best_test_acc={best_acc * 100:.2f}%")

    tensors = {name: param.detach().cpu().numpy().astype(np.float32) for name, param in model.state_dict().items()}
    manifest_path, bin_path = export_tensor_bundle(
        tensors,
        output_dir,
        metadata={
            "modelName": "MNIST Small CNN",
            "dataset": "MNIST",
            "inputShape": [1, 28, 28],
            "numClasses": 10,
            "totalParams": total_params,
            "testAccuracy": round(best_acc, 4),
            "layers": [
                {"name": "input", "label": "输入层", "shape": [28, 28, 1]},
                {"name": "conv1", "label": "卷积 1", "shape": [24, 24, 8], "kernel": 5},
                {"name": "pool1", "label": "池化 1", "shape": [12, 12, 8], "pool": 2},
                {"name": "conv2", "label": "卷积 2", "shape": [10, 10, 16], "kernel": 3},
                {"name": "pool2", "label": "池化 2", "shape": [5, 5, 16], "pool": 2},
                {"name": "fc1", "label": "全连接", "shape": [32]},
                {"name": "output", "label": "输出层", "shape": [10]},
            ],
        },
    )

    samples = select_representative_samples(model, test_dataset, device)
    samples_path = output_dir / "samples.json"
    samples_path.write_text(json.dumps(samples, separators=(",", ":")) + "\n", encoding="utf-8")

    print(f"Exported manifest: {manifest_path} ({manifest_path.stat().st_size:,} bytes)")
    print(f"Exported weights : {bin_path} ({bin_path.stat().st_size:,} bytes)")
    print(f"Exported samples : {samples_path} ({samples_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
