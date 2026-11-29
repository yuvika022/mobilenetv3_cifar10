"""Compact MobileNetV3 model from scratch for CIFAR-10 (32x32).

Inspired by Howard et al., "Searching for MobileNetV3" (ICCV 2019).
"""

from __future__ import annotations

from typing import List, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


class HSigmoid(nn.Module):
    """Hard-Sigmoid activation: ReLU6(x + 3) / 6."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu6(x + 3.0, inplace=True) / 6.0


class HSwish(nn.Module):
    """Hard-Swish activation: x * HSigmoid(x)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (F.relu6(x + 3.0, inplace=True) / 6.0)


class SqueezeExcite(nn.Module):
    """Lightweight Squeeze-and-Excitation block with ReLU and H-Sigmoid."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced_channels, channels, kernel_size=1, bias=True)
        self.hsigmoid = HSigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.pool(x)
        scale = self.relu(self.fc1(scale))
        scale = self.hsigmoid(self.fc2(scale))
        return x * scale


class MobileNetV3Block(nn.Module):
    """Inverted Residual (bneck) block for MobileNetV3.

    Structure:
      1x1 expansion conv -> depthwise kxk conv -> optional SE -> 1x1 linear projection
      with residual skip connection when stride == 1 and in_channels == out_channels.
    """

    def __init__(
        self,
        in_channels: int,
        exp_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        use_se: bool,
        nl_cls: Type[nn.Module],
    ) -> None:
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        padding = kernel_size // 2

        # 1x1 expansion conv
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, exp_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(exp_channels),
            nl_cls(),
        )

        # Depthwise kxk conv
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                exp_channels,
                exp_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=exp_channels,
                bias=False,
            ),
            nn.BatchNorm2d(exp_channels),
            nl_cls(),
        )

        # Optional Squeeze-and-Excite
        self.se = SqueezeExcite(exp_channels, reduction=4) if use_se else nn.Identity()

        # 1x1 linear projection (no non-linearity)
        self.project = nn.Sequential(
            nn.Conv2d(exp_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.expand(x)
        out = self.depthwise(out)
        out = self.se(out)
        out = self.project(out)
        if self.use_res_connect:
            out = out + x
        return out


class CompactMobileNetV3(nn.Module):
    """Compact 4-block MobileNetV3 adapted for 32x32 CIFAR-10 images."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()

        # Stem: 3x3 Conv2d (3 -> 16, stride=1) + BN + HSwish
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            HSwish(),
        )

        # 4 MobileNetV3 bneck blocks
        self.blocks = nn.Sequential(
            # 1. bneck 3x3: in=16, exp=16, out=16, SE=False, NL=ReLU, stride=1
            MobileNetV3Block(
                in_channels=16,
                exp_channels=16,
                out_channels=16,
                kernel_size=3,
                stride=1,
                use_se=False,
                nl_cls=lambda: nn.ReLU(inplace=True),
            ),
            # 2. bneck 3x3: in=16, exp=64, out=24, SE=False, NL=ReLU, stride=2
            MobileNetV3Block(
                in_channels=16,
                exp_channels=64,
                out_channels=24,
                kernel_size=3,
                stride=2,
                use_se=False,
                nl_cls=lambda: nn.ReLU(inplace=True),
            ),
            # 3. bneck 5x5: in=24, exp=72, out=40, SE=True, NL=HSwish, stride=2
            MobileNetV3Block(
                in_channels=24,
                exp_channels=72,
                out_channels=40,
                kernel_size=5,
                stride=2,
                use_se=True,
                nl_cls=HSwish,
            ),
            # 4. bneck 5x5: in=40, exp=120, out=80, SE=True, NL=HSwish, stride=2
            MobileNetV3Block(
                in_channels=40,
                exp_channels=120,
                out_channels=80,
                kernel_size=5,
                stride=2,
                use_se=True,
                nl_cls=HSwish,
            ),
        )

        # Redesigned Lightweight Last Stage / Classification Head
        self.last_conv = nn.Sequential(
            nn.Conv2d(80, 240, kernel_size=1, bias=False),
            nn.BatchNorm2d(240),
            HSwish(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(240, 512),
            HSwish(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.last_conv(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def summarize_model(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 32, 32),
    print_summary: bool = True,
) -> Tuple[int, int]:
    """Compute layer-wise shapes, trainable parameters, and approximate MACs.

    Returns:
        (total_trainable_params, total_macs)
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    records: List[Tuple[str, Tuple[int, ...], Tuple[int, ...], int, int]] = []
    hooks = []

    def make_hook(name: str):
        def hook(module: nn.Module, inputs, output):
            in_shape = tuple(inputs[0].shape)
            out_shape = tuple(output.shape)
            params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            macs = 0
            if isinstance(module, nn.Conv2d):
                _, out_c, out_h, out_w = out_shape
                k_h, k_w = module.kernel_size
                in_c = module.in_channels
                macs = out_h * out_w * out_c * (in_c // module.groups) * k_h * k_w
            elif isinstance(module, nn.Linear):
                macs = module.in_features * module.out_features
            records.append((name, in_shape, out_shape, params, macs))

        return hook

    # Register hooks on leaf Conv2d, Linear, AdaptiveAvgPool2d, and high-level stages
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.AdaptiveAvgPool2d)):
            hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        dummy = torch.zeros(input_size, device=device)
        _ = model(dummy)

    for h in hooks:
        h.remove()

    if was_training:
        model.train()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_macs = sum(r[4] for r in records)

    if print_summary:
        header = (
            f"{'Layer':<36} {'Input Shape':<20} {'Output Shape':<20} "
            f"{'Params':>10} {'MACs':>12}"
        )
        sep = "=" * len(header)
        print(sep)
        print("CompactMobileNetV3 Architecture Summary")
        print(sep)
        print(header)
        print("-" * len(header))
        for name, in_s, out_s, params, macs in records:
            print(
                f"{name:<36} {str(in_s):<20} {str(out_s):<20} "
                f"{params:>10,} {macs:>12,}"
            )
        print(sep)
        print(f"Total Trainable Parameters : {total_params:,}")
        print(f"Total Approximate MACs     : {total_macs:,} ({total_macs / 1e6:.3f}M MAdds)")
        print(sep)

    return total_params, total_macs


if __name__ == "__main__":
    net = CompactMobileNetV3(num_classes=10)
    summarize_model(net)
