from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBasicBlock(nn.Module):
    """Residual block with Squeeze-and-Excitation channel attention."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_c, max(out_c // 8, 8)),
            nn.SiLU(inplace=True),
            nn.Linear(max(out_c // 8, 8), out_c),
            nn.Sigmoid(),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        w = self.se(out).unsqueeze(-1).unsqueeze(-1)
        out = out * w
        return self.act(out + self.shortcut(x))


class CosineLinear(nn.Module):
    """L2-normalized cosine similarity classification head with fixed logit scale."""

    def __init__(self, in_features: int, out_features: int, scale: float = 24.0) -> None:
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(x_norm, w_norm)


class _BaseSymbolResNet(nn.Module):
    """Shared 4-stage SE-ResNet backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(SEBasicBlock(64, 64), SEBasicBlock(64, 64))
        self.stage2 = nn.Sequential(SEBasicBlock(64, 128, stride=2), SEBasicBlock(128, 128))
        self.stage3 = nn.Sequential(SEBasicBlock(128, 256, stride=2), SEBasicBlock(256, 256))
        self.stage4 = nn.Sequential(SEBasicBlock(256, 384, stride=2), SEBasicBlock(384, 384))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.stage4(x)


class SymbolResNet(_BaseSymbolResNet):
    """4-stage SE-ResNet with standard linear classification head."""

    def __init__(self, num_classes: int = 369) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(384 * 4 * 4),
            nn.Dropout(0.40),
            nn.Linear(384 * 4 * 4, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class CosineSymbolResNet(_BaseSymbolResNet):
    """4-stage SE-ResNet with L2-normalized cosine similarity classification head (scale=24.0)."""

    def __init__(self, num_classes: int = 369, scale: float = 24.0) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(384 * 4 * 4),
            nn.Dropout(0.40),
            nn.Linear(384 * 4 * 4, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            CosineLinear(512, num_classes, scale=scale),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def _shift_with_white(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Shift a (1, 1, H, W) tensor by (dy, dx) pixels, filling exposed borders with white (1.0)."""
    _, _, h, w = x.shape
    padded = F.pad(x, (abs(dx), abs(dx), abs(dy), abs(dy)), mode="constant", value=1.0)
    y0 = abs(dy) - dy
    x0 = abs(dx) - dx
    return padded[:, :, y0 : y0 + h, x0 : x0 + w]


def _thicken_ink(x: torch.Tensor) -> torch.Tensor:
    """Slightly thicken black ink (0.0) on white background (1.0) via blended 2x2 min-pool."""
    padded = F.pad(x, (0, 1, 0, 1), mode="constant", value=1.0)
    min_pooled = -F.max_pool2d(-padded, kernel_size=2, stride=1)
    return 0.5 * x + 0.5 * min_pooled


def _thin_ink(x: torch.Tensor) -> torch.Tensor:
    """Slightly thin black ink (0.0) on white background (1.0) via blended 2x2 max-pool."""
    padded = F.pad(x, (0, 1, 0, 1), mode="constant", value=1.0)
    max_pooled = F.max_pool2d(padded, kernel_size=2, stride=1)
    return 0.5 * x + 0.5 * max_pooled


def predict_with_tta(model: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
    """Run 5-view Test-Time Augmentation and average softmax probabilities (1, C).

    Views:
      1. Original
      2. 1px left/up shift (-1, -1)
      3. 1px right/down shift (+1, +1)
      4. Slight ink thicken
      5. Slight ink thin
    """
    views = torch.cat(
        [
            tensor,
            _shift_with_white(tensor, -1, -1),
            _shift_with_white(tensor, 1, 1),
            _thicken_ink(tensor),
            _thin_ink(tensor),
        ],
        dim=0,
    )
    with torch.no_grad():
        logits = model(views)
        probs = torch.softmax(logits, dim=1).mean(dim=0, keepdim=True)
    return probs


def predict_top_k(
    model: nn.Module,
    tensor: torch.Tensor,
    idx_to_latex: dict[int, str],
    top_k: int = 3,
) -> list[tuple[str, float, int]]:
    """Return Top-K (latex, confidence_pct, class_idx) predictions using 5-view TTA."""
    probs = predict_with_tta(model, tensor)
    k = max(1, min(top_k, len(idx_to_latex)))
    top_probs, top_indices = torch.topk(probs, k=k, dim=1)
    return [
        (idx_to_latex[int(idx)], round(float(prob) * 100.0, 2), int(idx))
        for prob, idx in zip(top_probs[0].tolist(), top_indices[0].tolist())
    ]


def load_model(
    checkpoint_path: str | Path,
    device: str = "cpu",
) -> Tuple[nn.Module, dict[int, str]]:
    """Load SymbolResNet or CosineSymbolResNet checkpoint and idx_to_latex mapping on CPU."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    raw_idx_to_latex = checkpoint["idx_to_latex"]
    idx_to_latex: dict[int, str] = {int(k): str(v) for k, v in raw_idx_to_latex.items()}
    num_classes = len(idx_to_latex)

    arch = str(checkpoint.get("arch", "SymbolResNet"))
    if arch == "CosineSymbolResNet":
        scale = float(checkpoint.get("cosine_scale", 24.0))
        model: nn.Module = CosineSymbolResNet(num_classes=num_classes, scale=scale)
    elif arch == "SymbolResNet":
        model = SymbolResNet(num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {arch}")

    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, idx_to_latex
