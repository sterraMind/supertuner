"""Pod LoRA：给 SD 的 Linear 层挂低秩旁路（rank 小、可调 scale）。

与 diffusers 自带 LoRA 的区别：这里直接在目标 Linear 上挂 forward hook，
   out = base(x) + up(down(x)) * (scale * alpha / rank)
scale 可在推理时随时调（set_lora_scale），用来扫 trigger 强度。
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn

_TARGET_DEFAULT = ["to_q", "to_k", "to_v", "to_out.0"]


def get_target_modules(model: nn.Module, suffixes: Sequence[str] | None = None) -> List[Tuple[str, nn.Linear]]:
    """返回 (module_name, Linear) 列表，name 以 suffixes 之一结尾。"""
    suffixes = tuple(suffixes or _TARGET_DEFAULT)
    found: List[Tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.endswith(suffixes):
            found.append((name, module))
    return found


def _sanitize(name: str) -> str:
    return name.replace(".", "__")


class PodLoRAPatch(nn.Module):
    """低秩旁路集合。挂到 model 上，并给 model 打 set_lora_scale。"""

    def __init__(self, model: nn.Module, targets: Iterable[Tuple[str, nn.Linear]], rank: int = 4, alpha: float = 1.0):
        super().__init__()
        # 不能直接 self.model = model，否则 patch.state_dict() 会把整个 UNet 都存进去
        object.__setattr__(self, "model", model)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = 1.0
        self._keys: List[str] = []
        self.downs = nn.ParameterDict()
        self.ups = nn.ParameterDict()
        self._handles = []

        targets = list(targets)
        if not targets:
            raise ValueError("PodLoRAPatch: no target Linear layers")
        for name, linear in targets:
            key = _sanitize(name)
            self._keys.append(key)
            self.downs[key] = nn.Parameter(torch.zeros(self.rank, linear.in_features))
            self.ups[key] = nn.Parameter(torch.zeros(linear.out_features, self.rank))
            nn.init.kaiming_uniform_(self.downs[key], a=5 ** 0.5)
            nn.init.zeros_(self.ups[key])
            self._handles.append(linear.register_forward_hook(self._make_hook(key)))

        model.set_lora_scale = self.set_lora_scale  # type: ignore[attr-defined]
        # 用 object.__setattr__ 避免 nn.Module 把 patch 注册成子模块（会 .to() 无限递归）
        object.__setattr__(model, "_pod_lora_patch", self)

    def _make_hook(self, key: str):
        def hook(module, inputs, output):
            x = inputs[0]
            if x.dtype != self.downs[key].dtype:
                x = x.to(self.downs[key].dtype)
            delta = torch.nn.functional.linear(
                torch.nn.functional.linear(x, self.downs[key]), self.ups[key]
            )
            return output + delta * (self.scale * self.alpha / self.rank)

        return hook

    def set_lora_scale(self, scale: float) -> None:
        self.scale = float(scale)

    def adapter_state_dict(self) -> dict:
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, targets={len(self._keys)}"

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
