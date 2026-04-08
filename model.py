import torch
import torch.nn as nn

from config import Chronos2Config
from layers import RobustScaling, Patch, ResidualBlock, Chronos2Encoder
from einops import rearrange, repeat

from typing import Optional


class Chronos2Model(nn.Module):
    """
    Chronos-2 Model

    pipeline (依照论文): 
    1. Robust Scaling
    2. Meta Features （时间索引 + 掩码）
    3. Patch ( REG Token ) & Embedding
    4. Group Attn  （具体是: Time Attn + Group Attn）
    5. Quantile Head 分位数预测头 
    """

    def __init__(self, config: Chronos2Config):
        super().__init__()
        self.config = config
        P = config.patch_size

        # 1
        self.robust_scaling = RobustScaling(use_arcsinh=config.use_arcsinh)

        # 3
        self.patch = Patch(patch_size=P)

        # concat [time_index, value, mask] -> 3*P
        self.input_patch_embedding = ResidualBlock(
            in_dim=P * 3,
            h_dim=config.d_ff,
            out_dim=config.d_model,
            dropout_p=config.dropout_rate,
        )

        # REG Token 嵌入（[PAD]=0, [REG]=1）
        if config.use_reg_token:
            self.reg_embedding = nn.Embedding(2, config.d_model)

        # 4 含group attn
        self.encoder = Chronos2Encoder(config)

        # 5
        self.num_quantiles = len(config.quantiles)
        self.register_buffer(
            "quantiles", torch.tensor(config.quantiles, dtype=torch.float32)
        )
        self.output_patch_embedding = ResidualBlock(
            in_dim=config.d_model,
            h_dim=config.d_ff,
            out_dim=self.num_quantiles * P,
            dropout_p=config.dropout_rate,
        )

    # 预处理 context (过去序列) 
    def _prepare_patched_context(
        self, context: torch.Tensor, context_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Returns:
            patched_context: [B, num_ctx_patches, 3*P]
            attention_mask: [B, num_ctx_patches]
            mean_std: 归一化参数
        """
        if context_mask is None:
            context_mask = (~torch.isnan(context)).float()
        else:
            context_mask = context_mask.float()

        B = context.shape[0]
        P = self.config.patch_size

        # 截断到最大上下文长度
        if context.shape[-1] > self.config.context_length:
            context = context[..., -self.config.context_length :]
            context_mask = context_mask[..., -self.config.context_length :]

        # robust scaling
        context, mean_std = self.robust_scaling(context)

        # patch
        patched_ctx = self.patch(context)           # [B, num_patches, P]
        patched_mask = torch.nan_to_num(self.patch(context_mask), nan=0.0)
        patched_ctx = torch.where(patched_mask > 0, patched_ctx, 0.0)

        num_ctx_patches = patched_ctx.shape[1]

        # attention_mask: patch 内至少有一个观测值 -> 1
        attn_mask = (patched_mask.sum(dim=-1) > 0).float()  # (B, num_ctx_patches)

        # time index j = [-C, -(C-1), ..., -1] / C
        total_len = num_ctx_patches * P
        time_idx = torch.arange(-total_len, 0, device=context.device, dtype=torch.float32)
        time_idx = repeat(time_idx, "(n p) -> b n p", b=B, n=num_ctx_patches, p=P)
        time_idx = time_idx / self.config.context_length

        # concat [time_index, value, mask]
        patched_ctx = torch.cat([time_idx, patched_ctx, patched_mask], dim=-1)

        return patched_ctx, attn_mask, mean_std

    # 预处理 future (未来序列) 
    def _prepare_patched_future(
        self,
        future_covariates: Optional[torch.Tensor],
        future_covariates_mask: Optional[torch.Tensor],
        mean_std: tuple[torch.Tensor, torch.Tensor],
        num_output_patches: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            patched_future: [B, num_output_patches, 3*P]
            patched_future_mask: [B, num_output_patches, P]
        """
        P = self.config.patch_size
        device = mean_std[0].device

        if future_covariates is not None:
            future_covariates, _ = self.robust_scaling(future_covariates, mean_std)
            if future_covariates_mask is None:
                future_covariates_mask = (~torch.isnan(future_covariates)).float()
            future_covariates = torch.where(future_covariates_mask > 0, future_covariates, 0.0)

            # 右补零对齐
            target_len = num_output_patches * P
            if target_len > future_covariates.shape[-1]:
                pad_len = target_len - future_covariates.shape[-1]
                future_covariates = F.pad(future_covariates, (0, pad_len), value=0.0)
                future_covariates_mask = F.pad(future_covariates_mask, (0, pad_len), value=0.0)

            patched_fc = rearrange(future_covariates, "b (n p) -> b n p", n=num_output_patches, p=P)
            patched_fc_mask = rearrange(future_covariates_mask, "b (n p) -> b n p", n=num_output_patches, p=P)
        else:
            patched_fc = torch.zeros(batch_size, num_output_patches, P, device=device)
            patched_fc_mask = torch.zeros(batch_size, num_output_patches, P, device=device)

        # time index j = [0, 1, ..., H-1] / C
        total_future_len = num_output_patches * P
        future_time_idx = torch.arange(0, total_future_len, device=device, dtype=torch.float32)
        future_time_idx = repeat(future_time_idx, "(n p) -> b n p", b=batch_size, n=num_output_patches, p=P)
        future_time_idx = future_time_idx / self.config.context_length

        patched_future = torch.cat([future_time_idx, patched_fc, patched_fc_mask], dim=-1)
        return patched_future, patched_fc_mask

    # 分位数回归损失
    def compute_loss(
        self,
        quantile_preds: torch.Tensor,
        future_target: torch.Tensor,
        future_target_mask: Optional[torch.Tensor],
        patched_future_mask: torch.Tensor,
        mean_std: tuple[torch.Tensor, torch.Tensor],
        num_output_patches: int,
    ) -> torch.Tensor:
        """
        仅计算预测值的损失，排除协变量与缺失值
        L = sum_q [ q * max(z - z_hat_q, 0) + (1-q) * max(z_hat_q - z, 0) ]
        """
        P = self.config.patch_size
        B = future_target.shape[0]

        # 归一化 target
        future_target, _ = self.robust_scaling(future_target, mean_std)
        future_target = future_target.unsqueeze(1)  # [B, 1, H]

        if future_target_mask is None:
            future_target_mask = (~torch.isnan(future_target)).float()
        else:
            future_target_mask = future_target_mask.unsqueeze(1).float()

        future_target = torch.where(future_target_mask > 0, future_target, 0.0)

        # 对齐长度（如果 target 短于预测）
        pred_len = quantile_preds.shape[-1]
        if pred_len > future_target.shape[-1]:
            pad_len = pred_len - future_target.shape[-1]
            future_target = F.pad(future_target, (0, pad_len), value=0.0)
            future_target_mask = F.pad(future_target_mask, (0, pad_len), value=0.0)

        # Loss
        quantiles = self.quantiles.view(1, -1, 1)  # [1, Q, 1]
        errors = future_target - quantile_preds
        loss = torch.abs(errors * ((future_target <= quantile_preds).float() - quantiles))

        # 排除未来序列中协变量的损失
        inv_fc_mask = 1.0 - rearrange(
            patched_future_mask, "b n p -> b 1 (n p)", b=B, n=num_output_patches, p=P
        )
        loss_mask = future_target_mask * inv_fc_mask
        loss = loss * loss_mask

        return loss.mean(dim=-1).sum(dim=-1).mean()

    # 前向传播
    def forward(
        self,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        group_ids: Optional[torch.Tensor] = None,
        future_covariates: Optional[torch.Tensor] = None,
        future_covariates_mask: Optional[torch.Tensor] = None,
        num_output_patches: int = 1,
        future_target: Optional[torch.Tensor] = None,
        future_target_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Returns:
            dict with keys: 'quantile_preds', 'loss' (if training)
        """
        B = context.shape[0]
        P = self.config.patch_size
        device = context.device

        # 预处理 context
        patched_ctx, attn_mask, mean_std = self._prepare_patched_context(context, context_mask)
        num_ctx_patches = attn_mask.shape[-1]

        # patch embedding
        input_embeds = self.input_patch_embedding(patched_ctx)  # (B, num_ctx, d_model)

        # REG Token，在历史序列和未来序列中加一行可学习的参数，可能可以让模型分清楚历史和未来？也可能提供自由度？
        #  没有实际语义
        if self.config.use_reg_token:
            reg_ids = torch.ones(B, 1, dtype=torch.long, device=device)
            reg_embeds = self.reg_embedding(reg_ids)  # (B, 1, d_model)
            input_embeds = torch.cat([input_embeds, reg_embeds], dim=1)
            attn_mask = torch.cat(
                [attn_mask, torch.ones(B, 1, device=device, dtype=attn_mask.dtype)], dim=1
            )

        # 预处理 future
        patched_future, patched_fc_mask = self._prepare_patched_future(
            future_covariates, future_covariates_mask, mean_std, num_output_patches, B
        )
        future_embeds = self.input_patch_embedding(patched_future)
        future_attn = torch.ones(B, num_output_patches, device=device, dtype=attn_mask.dtype)

        input_embeds = torch.cat([input_embeds, future_embeds], dim=1)
        attn_mask = torch.cat([attn_mask, future_attn], dim=1)

        if group_ids is None:
            group_ids = torch.arange(B, device=device, dtype=torch.long)

        hidden_states = self.encoder(input_embeds, group_ids, attn_mask)

        # quantile prediction head
        # 取最后 num_output_patches 个 hidden states
        forecast_embeds = hidden_states[:, -num_output_patches:]
        quantile_preds = self.output_patch_embedding(forecast_embeds)  # (B, num_out, Q*P)
        quantile_preds = rearrange(
            quantile_preds, "b n (q p) -> b q (n p)",
            n=num_output_patches, q=self.num_quantiles, p=P,
        )

        # 计算损失
        loss = None
        if future_target is not None:
            loss = self.compute_loss(
                quantile_preds, future_target, future_target_mask,
                patched_fc_mask, mean_std, num_output_patches,
            )

        # 反归一化
        # 将归一化空间的预测值还原到原始尺度
        qp_flat = rearrange(quantile_preds, "b q h -> b (q h)")
        qp_flat = self.robust_scaling.unscaling(qp_flat, mean_std)
        quantile_preds_unscaled = rearrange(
            qp_flat, "b (q h) -> b q h",
            q=self.num_quantiles, h=num_output_patches * P,
        )

        return {"quantile_preds": quantile_preds_unscaled, "loss": loss}

