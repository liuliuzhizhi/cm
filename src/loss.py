from collections.abc import Sequence
from typing import Tuple, Union, Optional
import math

import torch.nn.functional as F
import torch
from torch import nn
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


class PerceptualLoss(nn.Module):
    def __init__(
        self,
        *,
        net_type: Union[str, Tuple[str, ...]] = "vgg",
        l1_weight: float = 1.0,
        **kwargs):

        super().__init__()

        available_net_types = ("vgg", "alex", "squeeze")

        def _append_net_type(net_type: str):
            if net_type in available_net_types:
                self.lpips_losses.append(
                    LearnedPerceptualImagePatchSimilarity(net_type)
                )
            else:
                raise TypeError(
                    f"'net_type' should be one of {available_net_types}, "
                    f"got {net_type}"
                )

        self.lpips_losses = nn.ModuleList()

        if isinstance(net_type, str):
            _append_net_type(net_type)
        elif isinstance(net_type, Sequence):
            for _net_type in sorted(net_type):
                _append_net_type(_net_type)

        self.lpips_losses.requires_grad_(False)
        self.l1_weight = l1_weight

    def forward(self,
                input: torch.Tensor,
                target: torch.Tensor,
                mask: Optional[torch.Tensor] = None):
        """
        Args:
            input:  网络预测  (B, C, H, W)
            target: 真实值    (B, C, H, W)
            mask:   海洋mask  (1, H, W) 或 (B, 1, H, W)，True=海洋，False=陆地
                    为 None 时退化为原始行为（全部格点参与计算）
        """
        input  = input.clamp(-1.0, 1.0)
        target = target.clamp(-1.0, 1.0)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(0)          # (1, 1, H, W)
            mask = mask.float().to(input.device)  # 转为 float 用于乘法
            # 陆地区域置 0，避免影响 LPIPS 感知特征
            input_m  = input  * mask
            target_m = target * mask
        else:
            input_m  = input
            target_m = target

        # LPIPS：在 masked 后的图像上计算
        upscaled_input  = F.interpolate(input_m,  (224, 224), mode="bilinear")
        upscaled_target = F.interpolate(target_m, (224, 224), mode="bilinear")

        num_channels = upscaled_input.shape[1]
        lpips_total  = 0.0
        for c in range(num_channels):
            inp_c = upscaled_input[:,  c:c+1].repeat(1, 3, 1, 1)
            tgt_c = upscaled_target[:, c:c+1].repeat(1, 3, 1, 1)
            lpips_total += sum(
                _lpips_loss(inp_c, tgt_c)
                for _lpips_loss in self.lpips_losses
            )
        lpips_loss = lpips_total / max(1, num_channels)

        # L1：只在海洋格点上计算均值
        if mask is not None:
            diff = (input - target).abs()
            l1   = (diff * mask).sum() / mask.sum().clamp(min=1)
        else:
            l1 = F.l1_loss(input, target)

        return lpips_loss + self.l1_weight * l1


LPIPSLoss = PerceptualLoss


def _sobel_kernels(device: torch.device, dtype: torch.dtype):
    kx = torch.tensor([[1.0, 0.0, -1.0],
                       [2.0, 0.0, -2.0],
                       [1.0, 0.0, -1.0]], device=device, dtype=dtype) / 8.0
    ky = torch.tensor([[1.0, 2.0, 1.0],
                       [0.0, 0.0, 0.0],
                       [-1.0, -2.0, -1.0]], device=device, dtype=dtype) / 8.0
    return kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3)


def _sobel_gradients(field: torch.Tensor, dx: torch.Tensor, dy: float):
    kx, ky = _sobel_kernels(field.device, field.dtype)
    dfdx = F.conv2d(field, kx, padding=1) / dx
    dfdy = F.conv2d(field, ky, padding=1) / dy
    return dfdx, dfdy


def compute_physical_loss(pred: torch.Tensor,
                          target: torch.Tensor,
                          source_type: str,
                          epoch: int,
                          total_epochs: int,
                          config,
                          mask: Optional[torch.Tensor] = None) -> tuple:
    """
    Args:
        mask: 海洋mask (1,1,H,W) 或 (B,1,H,W)，True=海洋。
              为 None 时退化为原始行为。
    """
    if pred.shape[1] != 2 or target.shape[1] != 2:
        raise ValueError(
            "Physical loss expects 2-channel wind tensors (u,v).")

    u_pred = pred[:,  0:1]
    v_pred = pred[:,  1:2]
    u_tgt  = target[:, 0:1]
    v_tgt  = target[:, 1:2]

    if config.grid_latitudes is not None:
        lat     = torch.tensor(config.grid_latitudes,
                               device=pred.device, dtype=pred.dtype)
        lat_rad = torch.deg2rad(lat)
        dx_m    = (config.physical_dy_m * torch.cos(lat_rad)).clamp(min=1.0)
        dx      = dx_m.view(1, 1, -1, 1)
    else:
        dx = torch.tensor(config.physical_dx_m,
                          device=pred.device, dtype=pred.dtype)

    du_dx,   du_dy   = _sobel_gradients(u_pred, dx, config.physical_dy_m)
    dv_dx,   dv_dy   = _sobel_gradients(v_pred, dx, config.physical_dy_m)
    du_dx_t, du_dy_t = _sobel_gradients(u_tgt,  dx, config.physical_dy_m)
    dv_dx_t, dv_dy_t = _sobel_gradients(v_tgt,  dx, config.physical_dy_m)

    div_pred  = du_dx  + dv_dy
    div_tgt   = du_dx_t + dv_dy_t
    vort_pred = dv_dx  - du_dy
    vort_tgt  = dv_dx_t - du_dy_t

    speed_pred = torch.sqrt(u_pred ** 2 + v_pred ** 2 + 1e-12)
    speed_tgt  = torch.sqrt(u_tgt  ** 2 + v_tgt  ** 2 + 1e-12)

    # masked MSE
    def masked_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if mask is None:
            return F.mse_loss(a, b)
        m = mask.float().to(a.device)
        return ((a - b) ** 2 * m).sum() / m.sum().clamp(min=1)

    div_loss   = masked_mse(div_pred,   div_tgt)
    vort_loss  = masked_mse(vort_pred,  vort_tgt)
    speed_loss = masked_mse(speed_pred, speed_tgt)

    base = config.physical_base_weights[source_type]
    if config.physical_weight_strategy == 'cosine':
        factor = config.physical_weight_min + \
                 (config.physical_weight_max - config.physical_weight_min) * \
                 (1 - math.cos(math.pi * epoch / max(1, total_epochs))) / 2
    elif config.physical_weight_strategy == 'linear':
        factor = config.physical_weight_min + \
                 (config.physical_weight_max - config.physical_weight_min) * \
                 (epoch / max(1, total_epochs))
    else:
        factor = 0.5 * (config.physical_weight_min + config.physical_weight_max)

    if epoch < config.physical_warmup_pct * max(1, total_epochs):
        factor = factor * 0.6

    weights = {k: v * factor for k, v in base.items()}

    physical_loss = (weights["div"]   * div_loss +
                     weights["vort"]  * vort_loss +
                     weights["speed"] * speed_loss)

    return physical_loss, weights
