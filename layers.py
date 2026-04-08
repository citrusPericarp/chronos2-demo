import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from config import Chronos2Config
from einops import rearrange




class RobustScaling(nn.Module):
    """ Robust Scaling """

    def __init__(self, eps: float = 1e-5, use_arcsinh: bool = True):
        super().__init__()
        self.eps = eps
        self.use_arcsinh = use_arcsinh

    def forward(
        self,
        x: torch.Tensor,
        mean_std: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:

        orig_dtype =x.dtype
        x = x.to(torch.float32)

        if mean_std is None:
            mean = torch.nan_to_num(torch.nanmean(x, dim = -1, keepdim = True), nan = 0.0)
            std = torch.nan_to_num((x-mean).square().nanmean(dim=-1,keepdim = True).sqrt(),nan=1.0)
            std = torch.where(std == 0, self.eps, std)
        else:
            mean,std = mean_std

        x_scaled = (x - mean) / std

        if self.use_arcsinh:
            x_scaled = torch.arcsinh(x_scaled)

        x_scaled = x_scaled.to(orig_dtype)

        return x_scaled, (mean,std)

    def unscaling(self, x_scaled: torch.Tensor, mean_std: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        orig_dtype = x_scaled.dtype
        x_scaled = x_scaled.to(torch.float32)

        mean,std = mean_std

        if self.use_arcsinh:
            x_scaled = torch.sinh(x_scaled)

        x_scaled = x_scaled * std + mean
        x_scaled = x_scaled.to(orig_dtype)
        return x_scaled


class Patch(nn.Module):
    def __init__(self,patch_size:int):
        super().__init__()
        self.patch_size = patch_size

    def forward(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,L] -> [B,L/P,P]
        """
        L = x.shape[-1]
        if L % self.patch_size != 0:
            pad_len = self.patch_size - (L % self.patch_size)
            x = F.pad(x, (0, pad_len), "constant", torch.nan)

        return x.unfold(-1,self.patch_size,self.patch_size)


class LayerNorm(nn.Module):

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 也是仿照 T5 ，不减 mean 并加上 weight 效果会更好
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            x = x.to(self.weight.dtype)
        return self.weight * x


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        h_dim: int,
        out_dim: int,
        dropout_p: float = 0.1,
        use_layer_norm: bool = False,
        layer_norm_eps: float = 1e-6
    ):
        super().__init__()
        self.hidden_layer = nn.Linear(in_dim, h_dim)
        self.output_layer = nn.Linear(h_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout_p)
        self.act = nn.ReLU()
        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.layer_norm = LayerNorm(out_dim,eps=layer_norm_eps)

    def forward(self,x:torch.Tensor)->torch.Tensor:
        residual = self.residual_layer(x)
        x = self.hidden_layer(x)
        x = self.act(x)
        x = self.output_layer(x)
        x = self.dropout(x)
        out = x + residual
        if self.use_layer_norm:
            out = self.layer_norm(out)
        return out


class RoPE(nn.Module):
    
    def __init__(self,dim: int, base: int = 10000):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0/(base ** (torch.arange(0,dim,2).float() / dim))
        self.register_buffer("inv_freq",inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self,x:torch.Tensor,pos_ids:torch.Tensor
    ) -> tuple[torch.Tensor,torch.Tensor]:
        # [d] -> [1,d,1] -> [B,d,1]
        inv_freq = self.inv_freq[None,:,None].float().expand(pos_ids.shape[0],-1,1)
        # [B,L] -> [B,1,L]
        pos = pos_ids[:,None,:].float()
        # [B,d,L] -> [B,L,d]
        freqs = (inv_freq @ pos).transpose(1,2)
        emb = torch.cat([freqs,freqs],dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


    @staticmethod
    def rotate_half(x:torch.Tensor)->torch.Tensor:
        x1 = x[... , :x.shape[-1]//2]
        x2 = x[... , x.shape[-1]//2:]
        return torch.cat([-x2,x1],dim=-1)

    @staticmethod
    def apply(
        q:torch.Tensor, k:torch.Tensor, cos:torch.Tensor, sin:torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = cos.unsqueeze(1) # [B,L,d] -> [B,1,L,d]
        sin = sin.unsqueeze(1)
        q = q * cos + RoPE.rotate_half(q) * sin
        k = k * cos + RoPE.rotate_half(k) * sin
        return q, k


class MultiHeadAttention(nn.Module):

    def __init__(self, config: Chronos2Config):
        super().__init__()
        self.d_model = config.d_model
        self.d_kv = config.d_kv
        self.n_heads = config.num_heads
        self.inner_dim = self.n_heads * self.d_kv
        self.dropout_rate = config.dropout_rate

        self.q_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, self.d_model, bias=False)
        self.rope = RoPE(dim=self.d_kv, base=config.rope_theta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        pos_ids:Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        hidden_states: [B, L, d_model]
        mask:  [B, 1, q_len, kv_len]，有效位置 0，无效位置 -inf
        pos_ids: [B, L]
        """
        B, L, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(B, L, self.n_heads, self.d_kv).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, L, self.n_heads, self.d_kv).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.n_heads, self.d_kv).transpose(1, 2)

        if pos_ids is not None:
            cos, sin = self.rope(v, pos_ids)
            q, k = self.rope.apply(q, k, cos, sin)
                                                      # 似乎 T5 无 d_kv 的缩放，去掉效果更好
        scores = torch.matmul(q, k.transpose(-2, -1)) # * torch.rsqrt(torch.tensor(self.d_kv, dtype=q.dtype))
        scores = scores + mask
        attn_weights = F.softmax(scores.float(), dim=-1).to(scores.dtype)
        attn_weights = F.dropout(attn_weights, p=self.dropout_rate, training=self.training)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).reshape(B, L, self.inner_dim)
        return self.out_proj(out)


class TimeSelfAttention(nn.Module):
    """ 时间注意力 """

    def __init__(self, config: Chronos2Config):
        super().__init__()
        self.attn = MultiHeadAttention(config)
        self.layer_norm = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.layer_norm(hidden_states)
        attn_out = self.attn(normed, mask=attention_mask, pos_ids=pos_ids)
        return hidden_states + self.dropout(attn_out)


class GroupSelfAttention(nn.Module):
    """
    Group Attn

    chronos2 的实现是用 group_id 来构造二维掩码，从而实现分组。
    """

    def __init__(self, config: Chronos2Config):
        super().__init__()
        self.attn = MultiHeadAttention(config)
        self.layer_norm = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        group_time_mask: torch.Tensor  # 含有分组信息 [L,1,B,B]
    ) -> torch.Tensor:
        
        # 交换 batch 和 time 轴，使注意力沿 batch 维度（组内）计算
        hidden_states = rearrange(hidden_states, "b t d -> t b d")
        normed = self.layer_norm(hidden_states)
        attn_out = self.attn(normed, mask=group_time_mask)
        hidden_states = hidden_states + self.dropout(attn_out)
        return rearrange(hidden_states, "t b d -> b t d")



class FFN(nn.Module):

    def __init__(self, config: Chronos2Config):
        super().__init__()
        self.layer_norm = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.wi = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.act = nn.ReLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = self.layer_norm(hidden_states)  # pre_ln
        ff_out = self.wo(self.dropout(self.act(self.wi(normed))))
        return hidden_states + self.dropout(ff_out)  # 残差连接



class Chronos2EncoderBlock(nn.Module):

    def __init__(self, config: Chronos2Config):
        super().__init__()
        self.time_attn = TimeSelfAttention(config)
        self.group_attn = GroupSelfAttention(config)
        self.ffn = FFN(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pos_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        group_time_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.time_attn(hidden_states, attention_mask, pos_ids)
        hidden_states = self.group_attn(hidden_states, group_time_mask)
        hidden_states = self.ffn(hidden_states)
        return hidden_states



class Chronos2Encoder(nn.Module):
    """N 层 Encoder 堆叠 + Final LayerNorm"""

    def __init__(self, config: Chronos2Config):
        super().__init__()
        self.blocks = nn.ModuleList(
            [Chronos2EncoderBlock(config) for _ in range(config.num_layers)]
        )
        self.final_layer_norm = LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_rate)

    @staticmethod
    def build_time_attention_mask(
        attention_mask: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        # [B,L] -> [B,1,1,L]
        mask = attention_mask[:, None, None, :]
        mask = mask.to(dtype)
        return (1.0 - mask) * torch.finfo(dtype).min

    @staticmethod
    def build_group_time_mask(
        group_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """构造分组 * 时间联合掩码

        group_mask: [B,B] , 同组为 1,异组为 0
        外积 group_mask * attention_mask -> [B,B,L]
        重排为 [L,1,B,B]
        """
        group_mask = (group_ids[:, None] == group_ids[None, :]).float()
        combined = torch.einsum("qb, bt -> qbt", group_mask, attention_mask.float())
        combined = rearrange(combined, "q b t -> t 1 q b")
        return (1.0 - combined) * torch.finfo(dtype).min

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        group_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, _ = inputs_embeds.shape
        if attention_mask is None:
            attention_mask = torch.ones(B,L, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        if position_ids is None:
            position_ids = torch.arange(L, device=inputs_embeds.device).unsqueeze(0)

        time_mask = self.build_time_attention_mask(attention_mask, inputs_embeds.dtype)
        group_time_mask = self.build_group_time_mask(group_ids, attention_mask, inputs_embeds.dtype)

        h = self.dropout(inputs_embeds)
        for block in self.blocks:
            h = block(h, position_ids, time_mask, group_time_mask)

        h = self.final_layer_norm(h)
        return self.dropout(h)

