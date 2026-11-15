"""CRNN word recognizer: CNN feature extractor + BiLSTM + CTC head.

Input is a batch of [B, 1, 40, W] ink images; output is [T, B, C]
log-probabilities with T = W / 4 frames.

Architectures
-------------
* ``v2`` (default): strided convolutions instead of max-pooling. About 3x
  faster to train on CPU (pooling at full resolution was memory-bound and
  did not scale across cores) and works well in channels-last layout.
* ``v1``: the original max-pool network, kept so older model files load.
"""

from __future__ import annotations

import torch
from torch import nn

from app.ml.charset import NUM_CLASSES

DEFAULT_ARCH = "v2"


def _block(cin: int, cout: int, stride: int | tuple[int, int] = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class _HeightMean(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(2, keepdim=True)


def _features_v1() -> nn.Sequential:
    return nn.Sequential(
        _block(1, 32),
        nn.MaxPool2d(2, 2),  # 20 x W/2
        _block(32, 64),
        nn.MaxPool2d(2, 2),  # 10 x W/4
        _block(64, 112),
        _block(112, 112),
        nn.MaxPool2d((2, 1), (2, 1)),  # 5 x W/4
        _block(112, 160),
        _block(160, 160),
        nn.MaxPool2d((5, 1), (5, 1)),  # 1 x W/4
        nn.Dropout2d(0.1),
    )


def _features_v2() -> nn.Sequential:
    return nn.Sequential(
        _block(1, 32, 2),  # 20 x W/2
        _block(32, 64, 2),  # 10 x W/4
        _block(64, 112),
        _block(112, 112, (2, 1)),  # 5 x W/4
        _block(112, 160),
        _block(160, 160),
        _HeightMean(),  # 1 x W/4
        nn.Dropout2d(0.1),
    )


class CRNN(nn.Module):
    def __init__(
        self, num_classes: int = NUM_CLASSES, hidden: int = 160, arch: str = DEFAULT_ARCH
    ) -> None:
        super().__init__()
        self.arch = arch
        self.features = _features_v2() if arch == "v2" else _features_v1()
        self.rnn = nn.LSTM(
            160, hidden, num_layers=2, bidirectional=True, dropout=0.2, batch_first=False
        )
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)  # [B, C, 1, T]
        feats = feats.squeeze(2).permute(2, 0, 1).contiguous()  # [T, B, C]
        seq, _ = self.rnn(feats)
        return self.head(seq).log_softmax(-1)  # [T, B, K]


def output_lengths(widths: torch.Tensor) -> torch.Tensor:
    return torch.div(widths, 4, rounding_mode="floor").clamp(min=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
