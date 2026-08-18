"""Minimind 0.8B MoE 模型实现 (v5.0 单线架构: LatentMoE)。

融合架构组件：
  - KDA (Kimi Delta Attention): 线性注意力，chunkwise delta rule，固定循环状态矩阵，O(N) 复杂度
  - MLA (Multi-head Latent Attention): 门控、KV 潜在压缩，作为周期性全局注意力
  - LatentMoE: 半宽投影稀疏 FFN（8 路由专家 Top-2 + 1 共享专家，d_latent=d_model/2）
  - Block Attention Residuals: 跨块深度注意力，让浅层特征直达深层
  - NoPE: 无显式位置编码（位置信息由 KDA 递归衰减提供）

KDA:MLA = 3:1 混合，每 4 层为一个宏循环（3 KDA + 1 MLA），共 24 层（18 KDA + 6 MLA）。
对应 minimind-05b-plan.html v5.0 第 02 节配置（约 826M 总参数 / ~473M 激活参数）。

LatentMoE 稳定性设计（对应 v5.0 第 02 节 + 第 03 节改进路线 P0）：
  - 路由 z-loss (coeff=0.001): 抑制路由 logits 无界增长
  - 路由温度退火 (1.2→0.6): 训练早期探索，后期收敛专家分工
  - Quantile Balancing (每100步): 周期性校准 expert_bias 负载均衡
  - 专家 dropout (0.05): 训练态随机丢弃选中专家，提升鲁棒性
  - RMSNorm 聚合: Top-k 专家输出经 RMSNorm 加权合并，避免幅值漂移
  - 无辅助损失 bias 负载均衡: 可学习 selection bias 调节 Top-k 选择（DeepSeek-V3）

双模式推理 (thinking / non-thinking，对应 v5.0 第 04 节)：
  - thinking: Top-2 + 共享专家, 路由温度 0.6, KDA allow_neg_eigval=true (长程记忆)
  - non-thinking: Top-1 + 共享专家, 路由温度 1.0, KDA allow_neg_eigval=false (快速更新)

KDA 使用 flash-linear-attention 的 chunk/fused_recurrent 内核，并缓存 recurrent
state 与 Q/K/V 三路短卷积状态；运行 KDA 层必须安装 requirements.txt 固定的 FLA 版本。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin

try:
    from .configuration_minimind import MinimindConfig
except ImportError:
    from configuration_minimind import MinimindConfig


# =====================================================================================
# 基础组件
# =====================================================================================
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(input_dtype)


# =====================================================================================
# FLA-backed KDA adapter
# =====================================================================================
class FLAKDAttention(nn.Module):
    """KDA adapter using FLA chunk and fused-recurrent kernels."""

    def __init__(self, config: MinimindConfig, layer_idx: int):
        super().__init__()
        try:
            from fla.modules import FusedRMSNormGated, ShortConvolution
            from fla.ops.kda import chunk_kda, fused_recurrent_kda
            from fla.ops.kda.gate import fused_kda_gate
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "KDA requires flash-linear-attention with fla.ops.kda installed"
            ) from exc

        self._chunk_kda = chunk_kda
        self._fused_recurrent_kda = fused_recurrent_kda
        self._fused_kda_gate = fused_kda_gate
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.inner_dim = self.num_heads * self.head_dim
        # 双模式架构级差异点：thinking=true / non-thinking=false
        # 运行时可通过 model.set_inference_mode() 切换
        self.allow_neg_eigval = config.kda_allow_neg_eigval

        self.q_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.q_conv = ShortConvolution(self.inner_dim, config.kda_conv_size, activation="silu")
        self.k_conv = ShortConvolution(self.inner_dim, config.kda_conv_size, activation="silu")
        self.v_conv = ShortConvolution(self.inner_dim, config.kda_conv_size, activation="silu")

        self.beta_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.f_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, self.inner_dim, bias=False),
        )
        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads).uniform_(
                config.kda_a_log_min, config.kda_a_log_max
            ))
        )
        self.A_log._no_weight_decay = True
        self.dt_bias = nn.Parameter(torch.zeros(self.inner_dim))
        self.dt_bias._no_weight_decay = True
        self.g_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, self.inner_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(
            self.head_dim, activation="sigmoid", eps=config.rms_norm_eps
        )
        self.o_proj = nn.Linear(self.inner_dim, self.hidden_size, bias=False)

    @staticmethod
    def _unpack_state(past_state):
        if past_state is None:
            return None, (None, None, None)
        if not isinstance(past_state, dict):
            raise TypeError("KDA cache state must be a dict")
        return past_state.get("recurrent_state"), past_state.get(
            "conv_state", (None, None, None)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_state: Optional[dict] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        B, T, _ = hidden_states.shape
        recurrent_state, conv_state = self._unpack_state(past_state)
        conv_q, conv_k, conv_v = conv_state
        indices = cu_seqlens = None

        if attention_mask is not None and attention_mask.dim() == 2:
            from einops import rearrange
            from fla.layers.utils import get_unpad_data, index_first_axis

            mask = attention_mask[:, -T:]
            indices, cu_seqlens, _ = get_unpad_data(mask)
            hidden_for_kda = index_first_axis(
                rearrange(hidden_states, "b t ... -> (b t) ..."), indices
            ).unsqueeze(0)
        else:
            hidden_for_kda = hidden_states

        q, new_conv_q = self.q_conv(
            self.q_proj(hidden_for_kda), cache=conv_q,
            output_final_state=use_cache, cu_seqlens=cu_seqlens,
        )
        k, new_conv_k = self.k_conv(
            self.k_proj(hidden_for_kda), cache=conv_k,
            output_final_state=use_cache, cu_seqlens=cu_seqlens,
        )
        v, new_conv_v = self.v_conv(
            self.v_proj(hidden_for_kda), cache=conv_v,
            output_final_state=use_cache, cu_seqlens=cu_seqlens,
        )

        kernel_batch = hidden_for_kda.shape[0]
        q = q.view(kernel_batch, -1, self.num_heads, self.head_dim)
        k = k.view(kernel_batch, -1, self.num_heads, self.head_dim)
        v = v.view(kernel_batch, -1, self.num_heads, self.head_dim)
        f_gate = self.f_proj(hidden_for_kda).view(
            kernel_batch, -1, self.num_heads, self.head_dim
        )
        beta = self.beta_proj(hidden_for_kda).view(kernel_batch, -1, self.num_heads)
        if self.allow_neg_eigval:
            beta = beta * 2.0

        use_recurrent = use_cache and past_state is not None and not self.training and T == 1
        if use_recurrent:
            f_gate = self._fused_kda_gate(f_gate, self.A_log, self.dt_bias)
            output, new_recurrent = self._fused_recurrent_kda(
                q, k, v, f_gate, beta=beta,
                initial_state=recurrent_state, output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens,
            )
        else:
            output, new_recurrent = self._chunk_kda(
                q, k, v, f_gate, beta=beta,
                A_log=self.A_log, dt_bias=self.dt_bias,
                initial_state=recurrent_state, output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )

        output = self.o_norm(
            output,
            self.g_proj(hidden_for_kda).view(
                kernel_batch, -1, self.num_heads, self.head_dim
            ),
        )
        output = self.o_proj(output.reshape(kernel_batch, -1, self.inner_dim))

        if attention_mask is not None and attention_mask.dim() == 2:
            from fla.layers.utils import pad_input

            output = pad_input(output.squeeze(0), indices, B, T)
        else:
            output = output.view(B, T, self.hidden_size)

        state = None
        if use_cache:
            state = {
                "recurrent_state": new_recurrent,
                "conv_state": (new_conv_q, new_conv_k, new_conv_v),
            }
        return output, state


KDAttention = FLAKDAttention


# =====================================================================================
# MLA: Multi-head Latent Attention (Gated, NoPE)
# =====================================================================================
class MLAttention(nn.Module):
    """门控 MLA。NoPE（不解耦 RoPE），仅做 KV 潜在压缩。

    - c_KV = W_DKV @ h              # [B, T, d_c]  潜在压缩
    - K = W_UK @ c_KV, V = W_UV @ c_KV
    - Q = W_Q @ h
    - attn = softmax(Q K^T / sqrt(d_h)) V
    - O = W_O @ (attn * sigmoid(gate))
    KV cache 只存 c_KV（压缩后），节省显存。

    注意力后端由 config.attn_implementation 控制：
      - "sdpa"（默认）: F.scaled_dot_product_attention，CUDA bf16/fp16 下自动
        派发 Flash-Attention 内核（纯因果）或 memory-efficient 内核（带 padding），
        对应方案第 05 节 Flash Attention 2 要求
      - "eager": 手写 matmul + softmax（数值对照 / CPU 调试回退）
    """

    def __init__(self, config: MinimindConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.d_c = config.mla_kv_lora_rank
        self.inner_dim = self.num_heads * self.head_dim
        # 注意力后端："sdpa"（Flash-Attention 派发）或 "eager"
        self.attn_implementation = getattr(config, "attn_implementation", "sdpa")

        self.W_DKV = nn.Linear(self.hidden_size, self.d_c, bias=False)
        self.W_UK = nn.Linear(self.d_c, self.num_heads * self.head_dim, bias=False)
        self.W_UV = nn.Linear(self.d_c, self.num_heads * self.head_dim, bias=False)
        self.W_Q = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.W_O = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # 门控
        self.g_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_state: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = hidden_states.shape
        H, Dh = self.num_heads, self.head_dim

        c_kv = self.W_DKV(hidden_states)  # [B, T, d_c]
        if past_state is not None:
            c_kv_full = torch.cat([past_state, c_kv], dim=1)
        else:
            c_kv_full = c_kv
        new_kv = c_kv_full if use_cache else None

        k = self.W_UK(c_kv_full).view(B, -1, H, Dh).transpose(1, 2)  # [B, H, S, Dh]
        v = self.W_UV(c_kv_full).view(B, -1, H, Dh).transpose(1, 2)
        q = self.W_Q(hidden_states).view(B, T, H, Dh).transpose(1, 2)  # [B, H, T, Dh]

        S = k.shape[2]
        if self.attn_implementation == "eager":
            out = self._eager_attention(q, k, v, attention_mask, S)
        else:
            out = self._sdpa_attention(q, k, v, attention_mask, S)
        out = out.transpose(1, 2).reshape(B, T, H * Dh)

        # 门控
        gate = torch.sigmoid(self.g_proj(hidden_states))
        out = out * gate
        out = self.W_O(out)
        return out, new_kv

    def _eager_attention(self, q, k, v, attention_mask, S):
        """手写 matmul + softmax 参考实现（与 SDPA 数值等价）。"""
        B, H, T, Dh = q.shape
        scale = 1.0 / (Dh ** 0.5)
        attn = torch.matmul(q, k.transpose(-1, -2)) * scale  # [B, H, T, S]

        # 因果 + padding mask（右下对齐：带 cache 时最后 1 个 query 可看全部 S 个 key）
        causal = torch.triu(
            torch.full((T, S), float("-inf"), device=q.device, dtype=attn.dtype),
            diagonal=1 + S - T,
        )
        attn = attn + causal
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                # 有 cache 时 attention_mask 长度可能 >= S，取最后 S 个（对应实际 key 位置）
                am = attention_mask[:, -S:] if attention_mask.shape[1] >= S else attention_mask
                m = am[:, None, None, :S]
                attn = attn.masked_fill(m == 0, float("-inf"))
            elif attention_mask.dim() == 4:
                query_start = S - T if attention_mask.shape[2] >= S else 0
                attn = attn + attention_mask[
                    :, :, query_start:query_start + T, :S
                ]

        fully_masked = torch.isneginf(attn).all(dim=-1, keepdim=True)
        attn = attn.masked_fill(fully_masked, 0.0)
        attn = torch.softmax(attn, dim=-1).to(q.dtype)
        attn = attn.masked_fill(fully_masked, 0.0)
        return torch.matmul(attn, v)

    def _build_additive_mask(self, attention_mask, T, S, device, dtype):
        """构造 [B, 1, T, S] 加性 mask（因果 + padding，-inf 表示禁止）。

        无 attention_mask 时返回 None（纯因果走 is_causal 快速路径，
        torch SDPA 对 L != S 自动采用右下对齐因果，与 decode 语义一致）。
        """
        if attention_mask is None:
            return None
        if attention_mask.dim() == 2:
            # 有 cache 时 attention_mask 长度可能 >= S，取最后 S 个（对应实际 key 位置）
            am = attention_mask[:, -S:] if attention_mask.shape[1] >= S else attention_mask
            padding = torch.zeros((am.shape[0], 1, 1, S), device=device, dtype=dtype)
            padding = padding.masked_fill(am[:, None, None, :S] == 0, float("-inf"))
            causal = torch.triu(
                torch.full((T, S), float("-inf"), device=device, dtype=dtype),
                diagonal=1 + S - T,
            )
            mask = causal.unsqueeze(0) + padding
        elif attention_mask.dim() == 4:
            # 调用方提供的 4D 加性 mask（已含因果）
            query_start = S - T if attention_mask.shape[2] >= S else 0
            mask = attention_mask[:, :, query_start:query_start + T, :S]
        else:
            raise ValueError(f"unsupported attention_mask dim: {attention_mask.dim()}")
        mask = mask.to(dtype)
        # 全禁行（左 padding 的 query 位置）softmax 会出 NaN 且梯度不有限：
        # 整行置 0（softmax 得均匀分布，输出有限），这些位置不参与 loss，
        # 与 eager 路径的兜底策略一致
        fully_masked = torch.isneginf(mask).all(dim=-1, keepdim=True)
        if fully_masked.any():
            mask = mask.masked_fill(fully_masked, 0.0)
        return mask

    def _sdpa_attention(self, q, k, v, attention_mask, S):
        """F.scaled_dot_product_attention：CUDA bf16/fp16 下自动派发 Flash-Attention
        内核（纯因果无 mask）或 memory-efficient 内核（带 padding mask）。"""
        B, H, T, Dh = q.shape
        mask = self._build_additive_mask(attention_mask, T, S, q.device, q.dtype)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None,
        )


# =====================================================================================
# LatentMoE: 半宽投影稀疏 FFN (v5.0 唯一 FFN 形态)
# =====================================================================================
def _softcap(x: torch.Tensor, beta: float) -> torch.Tensor:
    """softcap(x; β) = β·tanh(x/β)：平滑上界，限制激活幅值。"""
    return beta * torch.tanh(x / beta)


class SiTUExpert(nn.Module):
    """单个专家 FFN，使用 SiTU-GLU 激活（Kimi K3 / Stable LatentMoE）。

    K3 的 SwiGLU 膨胀问题源于 W1·x 与 W2·x 同时出现 O(||x||^4) 级异常值。
    方案：将 SiLU 换为 SiTU（softcap 门控），并对 up 分支也做 softcap：

        SiTU-GLU(x) = W_down( softcap(W_g·x; β1) · σ(W_g·x) ⊙ softcap(W_u·x; β2) )

    其中 β1=4（门控），β2=25（up 分支）。

    LatentMoE 半宽投影：专家的中间维度 d_ff = d_latent = d_model/2，
    使每个专家参数成本压缩约一半（每专家 ≈ 2.46M）。
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        beta1: float = 4.0,
        beta2: float = 25.0,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.beta1 = beta1
        self.beta2 = beta2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        # SiTU(gate) = softcap(gate; β1) · σ(gate)
        h = _softcap(gate, self.beta1) * torch.sigmoid(gate)
        h = h * _softcap(up, self.beta2)
        return self.down_proj(h)


class LatentMoE(nn.Module):
    """LatentMoE 半宽投影稀疏 FFN (v5.0 唯一 FFN 形态)。

    Kimi K3 的 LatentMoE 设计，配合 SiTU-GLU 激活、RMSNorm 聚合、
    Quantile Balancing 负载均衡等稳定性设计。

    架构：
      - 共享专家 ×1：处理通用知识，每 token 必经
      - 路由专家 ×8，Top-2 激活：在潜在空间 d_latent=d_model/2 计算
      - SiTU-GLU 激活 + soft cap 限制激活幅值
      - 无辅助损失负载均衡：可学习 selection bias 调节 Top-k 选择（DeepSeek-V3）
      - 路由 z-loss (coeff=0.001)：抑制路由 logits 无界增长
      - 路由温度：softmax(logits/T)，训练态退火 1.2→0.6
      - 专家 dropout (0.05)：训练态随机丢弃选中专家
      - Quantile Balancing (每100步)：周期性校准 expert_bias
      - RMSNorm 聚合：Top-k 专家输出经 RMSNorm 加权合并

    双模式推理差异：
      - thinking: Top-2 + 共享, 路由温度 0.6
      - non-thinking: Top-1 + 共享, 路由温度 1.0
    """

    def __init__(self, config: MinimindConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.num_shared_experts = config.num_shared_experts
        self.hidden_size = config.hidden_size
        self.d_latent = config.moe_d_latent

        # 路由温度（训练态退火；推理态由 set_inference_mode 切换）
        # train_router_temperature_start: 退火起始值（moe_router_temperature=1.2）
        # train_router_temperature: 退火当前值（训练态 forward 实际使用的温度）
        # router_temperature: forward 读取值（推理模式下被切换为模式专属温度）
        self.train_router_temperature_start = config.moe_router_temperature
        self.train_router_temperature = config.moe_router_temperature
        self.router_temperature = config.moe_router_temperature
        self.router_temperature_min = config.moe_router_temperature_min
        # z-loss 系数
        self.z_loss_coeff = config.moe_router_z_loss_coeff
        # 专家 dropout
        self.expert_dropout = config.moe_expert_dropout
        # Quantile Balancing
        self.quantile_balancing_steps = config.moe_quantile_balancing_steps
        self.use_router_bias = config.moe_router_bias
        self.router_bias_update_rate = config.moe_router_bias_update_rate
        # RMSNorm 聚合
        self.use_rms_aggregation = config.moe_rms_aggregation

        # 路由：输出未加 bias 的 logits（用于 softmax 组合权重）
        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        if self.use_router_bias:
            # 仅用于 Top-k 选择的持久化 bias；训练时由 detached load 统计更新。
            self.register_buffer("expert_bias", torch.zeros(self.num_experts))
        else:
            self.register_buffer("expert_bias", torch.zeros(self.num_experts), persistent=False)

        # Quantile Balancing 累积器
        self.register_buffer("load_accumulator", torch.zeros(self.num_experts))
        self._forward_count = 0

        # 共享专家（每 token 必经，处理通用知识）
        self.shared_experts = nn.ModuleList(
            [
                SiTUExpert(
                    config.hidden_size,
                    config.shared_expert_intermediate_size,
                    config.situ_beta1,
                    config.situ_beta2,
                )
                for _ in range(self.num_shared_experts)
            ]
        )
        # 路由专家（Top-k 选择，在半宽潜在空间计算）
        self.experts = nn.ModuleList(
            [
                SiTUExpert(
                    config.hidden_size,
                    config.moe_intermediate_size,
                    config.situ_beta1,
                    config.situ_beta2,
                )
                for _ in range(self.num_experts)
            ]
        )

        # RMSNorm 聚合：Top-k 路由专家输出经 RMSNorm 加权合并，避免幅值漂移
        if self.use_rms_aggregation:
            self.aggregation_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.aggregation_norm = None

        # 最近一次 forward 的 z-loss（供模型层聚合）
        self.aux_loss: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H = x.shape
        flat_x = x.view(-1, H)  # [N, H]

        # 共享专家（每 token 必经）
        shared_out = torch.zeros_like(flat_x)
        for e in self.shared_experts:
            shared_out = shared_out + e(flat_x)

        # 路由 logits
        logits = self.gate(flat_x)  # [N, E]

        # 路由 z-loss：抑制路由 logits 无界增长 (DeepSeek-V3 风格)
        # z_loss = coeff * mean(logits²)
        z_loss = self.z_loss_coeff * (logits.float() ** 2).mean()
        self.aux_loss = z_loss

        # 路由温度缩放：softmax(logits / T)
        # 高温 → 更均匀分布（探索）；低温 → 更集中（收敛）
        temp = self.router_temperature if self.router_temperature > 0 else 1.0
        scaled_logits = logits / temp
        routing_weights = torch.softmax(scaled_logits, dim=-1)  # [N, E]

        # Top-k 选择（在温度缩放后的 logits + bias 上选择）
        sel_logits = scaled_logits + self.expert_bias.to(scaled_logits.dtype)
        k = min(self.num_experts_per_tok, self.num_experts)
        _, topk_idx = torch.topk(sel_logits, k=k, dim=-1)  # [N, k]
        weights = torch.gather(routing_weights, -1, topk_idx)  # [N, k]

        # 专家 dropout（训练态随机丢弃选中专家，提升鲁棒性）
        if self.training and self.expert_dropout > 0 and k > 1:
            drop_mask = torch.rand_like(weights) < self.expert_dropout
            # 确保至少保留 1 个专家
            all_dropped = drop_mask.all(dim=-1, keepdim=True)
            drop_mask = drop_mask & ~all_dropped
            weights = weights.masked_fill(drop_mask, 0.0)
            # 重新归一化
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)

        # 负载均衡：累积 + 周期性 bias 更新（仅训练态；推理态不应变更持久化 bias）
        if self.training and self.use_router_bias:
            with torch.no_grad():
                load = torch.bincount(
                    topk_idx.reshape(-1), minlength=self.num_experts
                ).to(self.expert_bias.dtype)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(load)

                # 每步 bias 微调（DeepSeek-V3 风格）
                centered_load = load - load.mean()
                self.expert_bias.sub_(
                    self.router_bias_update_rate * centered_load / max(flat_x.shape[0], 1)
                )

                # Quantile Balancing：每 N 步做更强的偏差校准
                self.load_accumulator += load
                self._forward_count += 1
                if self._forward_count >= self.quantile_balancing_steps:
                    avg_accum = self.load_accumulator.mean()
                    deviation = self.load_accumulator - avg_accum
                    # 比每步更新强 2× 的校准
                    self.expert_bias.sub_(
                        2.0 * self.router_bias_update_rate
                        * deviation / max(self.load_accumulator.sum(), 1)
                    )
                    self.load_accumulator.zero_()
                    self._forward_count = 0

        # 按专家聚合路由输出（仅对选中该专家的 token 执行专家前向，真稀疏）
        routed_out = torch.zeros_like(flat_x)
        for e in range(self.num_experts):
            mask = (topk_idx == e).any(dim=-1)  # [N]
            if mask.any():
                # 该专家被选中的 token 的组合权重
                w = torch.where(
                    topk_idx == e, weights, torch.zeros_like(weights)
                ).sum(dim=-1)  # [N]
                routed_out[mask] = routed_out[mask] + (
                    w[mask].unsqueeze(-1) * self.experts[e](flat_x[mask])
                )

        # RMSNorm 聚合：路由专家输出经 RMSNorm 合并，避免专家间幅值漂移
        if self.aggregation_norm is not None:
            routed_out = self.aggregation_norm(routed_out)

        out = shared_out + routed_out
        return out.view(B, T, H)

    def update_router_temperature(self, current_step: int, total_steps: int) -> float:
        """路由温度线性退火：moe_router_temperature → moe_router_temperature_min。

        训练态（self.training）下同步更新 forward 实际使用的 router_temperature；
        否则仅更新退火缓存值 train_router_temperature（供切回训练态时恢复）。

        Args:
            current_step: 当前全局训练步数
            total_steps: 总训练步数
        Returns:
            退火后的温度值
        """
        if total_steps <= 0:
            return self.train_router_temperature
        progress = min(max(current_step / total_steps, 0.0), 1.0)
        temp = self.train_router_temperature_start + (
            self.router_temperature_min - self.train_router_temperature_start
        ) * progress
        self.train_router_temperature = temp
        if self.training:
            self.router_temperature = temp
        return temp


# =====================================================================================
# Block Attention Residuals (AttnRes)
# =====================================================================================
class AttentionResidual(nn.Module):
    """Block Attention Residuals (Kimi K3)。

    将 num_hidden_layers 划分为 attn_res_num_blocks 个块（3 块 × 8 层）。
    每层维护一个低秩 pseudo-query，与此前各块的 partial-sum 表示（RMSNorm 后）
    在深度轴上做注意力，选择性聚合历史层信息。

    参数开销 ≈ num_layers * 2 * hidden * low_rank ≈ 1.0M（low_rank=16, hidden=1280）。
    """

    def __init__(self, config: MinimindConfig):
        super().__init__()
        self.num_blocks = config.attn_res_num_blocks
        self.low_rank = config.attn_res_low_rank
        self.scale = config.attn_res_scale
        self.hidden_size = config.hidden_size

        # 每层一对低秩投影：h -> r -> 查询
        # F.linear 期望 weight 形状 [out, in]
        self.q_down = nn.Parameter(
            torch.empty(config.num_hidden_layers, self.low_rank, config.hidden_size)
        )
        self.q_up = nn.Parameter(
            torch.empty(config.num_hidden_layers, config.hidden_size, self.low_rank)
        )
        # 输出门控（每层一个标量 + 一个投影）
        self.o_gate = nn.Parameter(torch.zeros(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        nn.init.normal_(self.q_down, std=config.initializer_range)
        nn.init.normal_(self.q_up, std=config.initializer_range)

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        block_states: List[torch.Tensor],
    ) -> torch.Tensor:
        """对当前层输出做跨块深度注意力。

        hidden_states: [B, T, H] 当前层输出
        block_states:  之前各块边界处的 partial-sum 表示（每个 [B, T', H]）
        """
        if not block_states:
            return hidden_states
        B, T, H = hidden_states.shape
        # 增量解码时 T==1 而 block_states 来自 prefill（T'>1），跨块注意力无法对齐 token 轴，
        # 此时跳过（块内残差已足够；完整跨块聚合需将 block_states 纳入缓存，留作后续优化）
        if block_states[0].shape[1] != T:
            return hidden_states
        n_prev = len(block_states)

        # pseudo-query: [B, T, H] (低秩)
        q = F.linear(hidden_states, self.q_down[layer_idx])  # [B, T, r]
        q = F.linear(q, self.q_up[layer_idx])  # [B, T, H]

        # keys: [B, n_prev, T, H]
        keys = torch.stack(block_states, dim=1)
        keys_norm = self.norm(keys)

        # 逐 token 跨块注意力
        scores = torch.einsum("bth,bnth->btn", q, keys_norm) / (H ** 0.5)  # [B, T, n_prev]
        weights = torch.softmax(scores.float(), dim=-1).to(hidden_states.dtype)
        agg = torch.einsum("btn,bnth->bth", weights, keys_norm)  # [B, T, H]

        gate = torch.sigmoid(self.o_gate[layer_idx]) * self.scale
        return hidden_states + gate * agg


# =====================================================================================
# Decoder Layer
# =====================================================================================
class MinimindDecoderLayer(nn.Module):
    """单层 decoder。根据 config.is_kda_layer 选择 KDA 或 MLA，FFN 始终为 LatentMoE。"""

    def __init__(self, config: MinimindConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_kda = config.is_kda_layer(layer_idx)
        if self.is_kda:
            self.attn = KDAttention(config, layer_idx)
        else:
            self.attn = MLAttention(config, layer_idx)
        # v5.0: LatentMoE 为唯一 FFN 形态（删除 Dense SwiGLU 路径）
        self.ffn = LatentMoE(config)
        self.norm1 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def _dbg_finite_check(self, tensor, tag, layer_idx):
        if os.environ.get("MINIMIND_DEBUG_FINITE") != "1":
            return
        if torch.isfinite(tensor).all():
            return
        import time as _time
        rank = int(os.environ.get("RANK", "-1"))
        msg = f"[DBG L{layer_idx} R{rank}] non-finite at {tag}"
        line = f'{int(_time.time()*1000)} {msg} abs_max={float(torch.nan_to_num(tensor.float()).abs().max().item())}\n'
        try:
            with open(f'/tmp/minimind_dbg_rank{rank}.log', 'a') as f:
                f.write(line)
        except Exception:
            pass
        raise FloatingPointError(msg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_state: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # PreNorm 残差
        residual = hidden_states
        h = self.norm1(hidden_states)
        attn_out, new_state = self.attn(
            h, attention_mask=attention_mask, past_state=past_state, use_cache=use_cache
        )
        self._dbg_finite_check(attn_out, f"layer{self.layer_idx}_attn_out", self.layer_idx)
        hidden_states = residual + attn_out
        self._dbg_finite_check(hidden_states, f"layer{self.layer_idx}_attn_residual", self.layer_idx)

        residual = hidden_states
        h = self.norm2(hidden_states)
        ffn_out = self.ffn(h)
        self._dbg_finite_check(ffn_out, f"layer{self.layer_idx}_ffn_out", self.layer_idx)
        hidden_states = residual + ffn_out
        self._dbg_finite_check(hidden_states, f"layer{self.layer_idx}_ffn_residual", self.layer_idx)
        return hidden_states, new_state


# =====================================================================================
# 模型主体
# =====================================================================================
@dataclass
class MinimindPastKeyValues(DynamicCache):
    """缓存：KDA 层存循环状态 [B,H,D,Dv]，MLA 层存压缩 c_KV [B,S,d_c]。

    继承 DynamicCache 以兼容 transformers 5.x 的 generate() 缓存管理。
    """
    kda_states: List[Optional[dict]] = None
    mla_keys: List[Optional[torch.Tensor]] = None
    attn_res_states: List[Optional[torch.Tensor]] = None
    sequence_length: int = 0

    def __post_init__(self):
        # dataclass 不调用父类 __init__，手动补
        super().__init__()

    def __getitem__(self, idx):
        return (self.kda_states[idx], self.mla_keys[idx])

    def __len__(self):
        return max(len(self.kda_states or []), len(self.mla_keys or []))

    @staticmethod
    def _map_tensors(value, transform):
        if isinstance(value, torch.Tensor):
            return transform(value)
        if isinstance(value, dict):
            return {
                key: MinimindPastKeyValues._map_tensors(item, transform)
                for key, item in value.items()
            }
        if isinstance(value, tuple):
            return tuple(
                MinimindPastKeyValues._map_tensors(item, transform)
                for item in value
            )
        if isinstance(value, list):
            return [
                MinimindPastKeyValues._map_tensors(item, transform)
                for item in value
            ]
        return value

    @staticmethod
    def _first_tensor(value):
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, dict):
            value = value.values()
        if isinstance(value, (tuple, list)) or hasattr(value, "__iter__"):
            for item in value:
                tensor = MinimindPastKeyValues._first_tensor(item)
                if tensor is not None:
                    return tensor
        return None

    @property
    def batch_size(self) -> int:
        tensor = self._first_tensor(
            (self.kda_states or [], self.mla_keys or [], self.attn_res_states or [])
        )
        return -1 if tensor is None else tensor.shape[0]

    @property
    def is_initialized(self) -> bool:
        return self._first_tensor(
            (self.kda_states or [], self.mla_keys or [], self.attn_res_states or [])
        ) is not None

    def _transform_batch(self, transform):
        self.kda_states = self._map_tensors(self.kda_states, transform)
        self.mla_keys = self._map_tensors(self.mla_keys, transform)
        self.attn_res_states = self._map_tensors(self.attn_res_states, transform)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self.sequence_length:
            return self.sequence_length
        for latent_kv in self.mla_keys or []:
            if latent_kv is not None:
                return latent_kv.shape[1]
        return 0

    def get_max_length(self, layer_idx: Optional[int] = None) -> int:
        return -1

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def reorder_cache(self, beam_idx: torch.LongTensor):
        self._transform_batch(
            lambda tensor: tensor.index_select(0, beam_idx.to(tensor.device))
        )

    def batch_repeat_interleave(self, repeats: int):
        self._transform_batch(
            lambda tensor: tensor.repeat_interleave(repeats, dim=0)
        )

    def batch_select_indices(self, indices: torch.Tensor):
        self._transform_batch(
            lambda tensor: tensor.index_select(0, indices.to(tensor.device))
        )

    @classmethod
    def empty(cls, num_layers: int) -> "MinimindPastKeyValues":
        return cls(
            kda_states=[None] * num_layers,
            mla_keys=[None] * num_layers,
            attn_res_states=[],
            sequence_length=0,
        )


class MinimindModel(PreTrainedModel):
    config_class = MinimindConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_cache_class = True
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _no_split_modules = ["MinimindDecoderLayer"]

    def __init__(self, config: MinimindConfig):
        super().__init__(config)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [MinimindDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.attn_res = AttentionResidual(config)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        # 层 -> 所属 block
        self.layers_per_block = config.layers_per_block
        # gradient_checkpointing 开关（HF 4.x 通过 _set_gradient_checkpointing 设置）
        self.gradient_checkpointing = False

        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_aux_loss(self) -> torch.Tensor:
        """聚合所有 LatentMoE 层的路由 z-loss，供训练器加入总 loss。"""
        total = None
        for layer in self.layers:
            aux = layer.ffn.aux_loss
            if aux is not None:
                total = aux if total is None else total + aux
        return total

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[MinimindPastKeyValues] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
    ) -> BaseModelOutputWithPast:
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("input_ids 与 inputs_embeds 不能同时给定")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds  # [B, T, H]

        if past_key_values is None or not isinstance(past_key_values, MinimindPastKeyValues):
            # generate() 首步会传入空 DynamicCache，视作无历史状态
            past_key_values = MinimindPastKeyValues.empty(self.config.num_hidden_layers)
        else:
            # 复用缓存时确保列表可写
            past_key_values.kda_states = list(past_key_values.kda_states)
            past_key_values.mla_keys = list(past_key_values.mla_keys)

        # AttnRes 块状态：每个完成的 block 在边界处保存 partial-sum 表示
        block_states: List[torch.Tensor] = []
        cur_block = 0
        block_sum = None  # 当前 block 累加

        all_kda_states = list(past_key_values.kda_states)
        all_mla_keys = list(past_key_values.mla_keys)

        for idx, layer in enumerate(self.layers):
            layer_past_kda = all_kda_states[idx]
            layer_past_mla = all_mla_keys[idx]
            past_state = layer_past_kda if layer.is_kda else layer_past_mla

            # gradient_checkpointing 下检查点在层内（_dbg_finite_check），
            # 但 use_reentrant=True 时层内 raise 会被 checkpoint 捕获并触发重计算，
            # 可能导致信息丢失。调试时临时关闭 reentrant 改用非重入模式。
            if getattr(self, "gradient_checkpointing", False) and self.training:
                _reentrant = os.environ.get("MINIMIND_DEBUG_FINITE") != "1"
                hidden_states, new_state = torch.utils.checkpoint.checkpoint(
                    layer, hidden_states, attention_mask, past_state, use_cache,
                    use_reentrant=_reentrant,
                )
            else:
                hidden_states, new_state = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    past_state=past_state,
                    use_cache=use_cache,
                )

            if use_cache:
                if layer.is_kda:
                    all_kda_states[idx] = new_state
                else:
                    all_mla_keys[idx] = new_state

            bid = self.config.block_id_for_layer(idx)
            if bid != cur_block:
                # 进入新块前先登记刚完成块，确保本块首层可访问它。
                if block_sum is not None:
                    block_states.append(block_sum)
                cur_block = bid
                block_sum = None

            # Block AttnRes：在每层输出上做跨块深度注意力。
            hidden_states = self.attn_res(hidden_states, idx, block_states)

            if block_sum is None:
                block_sum = hidden_states
            else:
                block_sum = block_sum + hidden_states

        # 最后一块的 partial-sum 也加入（供后续可能使用）
        # 注意：不参与本模型 forward 的跨块注意力（已无后续层）

        hidden_states = self.norm(hidden_states)

        new_past = MinimindPastKeyValues(
            kda_states=all_kda_states,
            mla_keys=all_mla_keys,
            attn_res_states=[],
            sequence_length=past_key_values.get_seq_length() + hidden_states.shape[1]
            if use_cache else 0,
        ) if use_cache else None

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=new_past,
            hidden_states=None,
            attentions=None,
        )


class MinimindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MinimindConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_cache_class = True
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    # transformers 5.x: dict mapping tied target -> source
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _no_split_modules = ["MinimindDecoderLayer"]

    def __init__(self, config: MinimindConfig):
        super().__init__(config)
        self.config = config
        self.model = MinimindModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # 当前推理模式（thinking / non-thinking）；None 表示训练态（用 config 默认值）。
        # 注意：构造时不应用推理模式，训练态保持 LatentMoE.__init__ 初始化的
        # moe_router_temperature（1.2，退火起始值）与 config.kda_allow_neg_eigval。
        self.inference_mode = getattr(config, "inference_mode", None)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new):
        self.lm_head = new

    # =================================================================
    # 双模式推理 (thinking / non-thinking, v5.0 第 04 节)
    # =================================================================
    def set_inference_mode(self, mode: Optional[str]):
        """切换双模式推理配置；传入 None 恢复训练态配置。

        thinking 模式：
          - 路由专家 Top-2 + 共享专家（更强组合表达）
          - 路由温度 0.6（低，更集中）
          - KDA allow_neg_eigval=true（长程记忆全开，支撑推理链跨距离引用）

        non-thinking 模式：
          - 路由专家 Top-1 + 共享专家（省 1/3 专家算力）
          - 路由温度 1.0（高，快速选择）
          - KDA allow_neg_eigval=false（递归更新更快）

        None（训练态）：
          - 恢复 config.num_experts_per_tok（Top-2）
          - 恢复各层当前退火温度（moe_router_temperature 1.2 → 0.6 退火中的当前值）
          - 恢复 config.kda_allow_neg_eigval

        Args:
            mode: "thinking" / "non-thinking" / None
        """
        assert mode in ("thinking", "non-thinking", None), f"未知推理模式: {mode}"
        self.inference_mode = mode
        self._apply_inference_mode(mode)

    def _apply_inference_mode(self, mode: Optional[str]):
        """将推理模式配置应用到所有层；mode=None 时恢复训练态配置。"""
        if mode == "thinking":
            experts_per_tok = self.config.thinking_experts_per_tok
            router_temp: Optional[float] = self.config.thinking_router_temperature
            neg_eigval = True
        elif mode == "non-thinking":
            experts_per_tok = self.config.non_thinking_experts_per_tok
            router_temp = self.config.non_thinking_router_temperature
            neg_eigval = False
        else:
            # 训练态：恢复 config 默认值；温度恢复各层自己的退火当前值
            experts_per_tok = self.config.num_experts_per_tok
            router_temp = None
            neg_eigval = self.config.kda_allow_neg_eigval

        for layer in self.model.layers:
            # LatentMoE 路由配置
            layer.ffn.num_experts_per_tok = experts_per_tok
            if router_temp is not None:
                layer.ffn.router_temperature = router_temp
            else:
                layer.ffn.router_temperature = layer.ffn.train_router_temperature
            # KDA 记忆配置
            if layer.is_kda:
                layer.attn.allow_neg_eigval = neg_eigval

    def update_router_temperature(self, current_step: int, total_steps: int) -> float:
        """路由温度退火（v5.0 第 03 节改进 2 / 第 06 节专家路由策略）。

        由训练循环/回调在每个 global step 调用，将路由温度从
        moe_router_temperature（1.2，早期鼓励探索）线性退火至
        moe_router_temperature_min（0.6，后期收敛专家分工）。
        训练态（model.train()）下同步更新 forward 实际使用的温度；
        推理模式下仅更新退火缓存值，不干扰当前推理温度。

        Args:
            current_step: 当前全局训练步数
            total_steps: 总训练步数
        Returns:
            退火后的温度值
        """
        temp = None
        for layer in self.model.layers:
            temp = layer.ffn.update_router_temperature(current_step, total_steps)
        return temp

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[MinimindPastKeyValues] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )
        hidden_states = outputs.last_hidden_state
        # #region debug-point C:hidden-finite
        if os.environ.get("MINIMIND_DEBUG_FINITE") == "1" and not torch.isfinite(hidden_states).all():
            import time as _time, os as _os
            rank = int(_os.environ.get("RANK", "-1"))
            msg = f"[DBG R{rank}] non-finite final hidden states"
            line = f'{int(_time.time()*1000)} {msg} abs_max={float(torch.nan_to_num(hidden_states.float()).abs().max().item())}\n'
            try:
                with open(f'/tmp/minimind_dbg_rank{rank}.log', 'a') as f:
                    f.write(line)
            except Exception:
                pass
            raise FloatingPointError(msg)
        # #endregion

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            # #region debug-point C:loss-finite
            if os.environ.get("MINIMIND_DEBUG_FINITE") == "1" and not torch.isfinite(loss):
                import time as _time, os as _os
                rank = int(_os.environ.get("RANK", "-1"))
                msg = f"[DBG R{rank}] non-finite loss"
                line = f'{int(_time.time()*1000)} {msg} logits_abs_max={float(torch.nan_to_num(shift_logits.float()).abs().max().item())} valid_labels={int((shift_labels != -100).sum().item())}\n'
                try:
                    with open(f'/tmp/minimind_dbg_rank{rank}.log', 'a') as f:
                        f.write(line)
                except Exception:
                    pass
                raise FloatingPointError(msg)
            # #endregion

            # 加入路由 z-loss 辅助损失（v5.0: coeff=0.001 × 层数）
            # z-loss 系数已在每个 LatentMoE 的 z_loss_coeff 中包含（0.001），
            # 这里聚合所有层的 z-loss 并加入主 loss
            aux_loss = self.model.get_aux_loss()
            if aux_loss is not None:
                loss = loss + aux_loss

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=None,
            attentions=None,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        **kwargs,
    ):
        """transformers 4.x generate() 调用。

        根据 past_key_values 中 MLA 缓存的序列长度切片 input_ids：
        prefill 传全序列，decode 只传最后一个 token。
        KDA 层用固定循环状态、MLA 层用 c_KV 累积，past_key_values 跨步复用。
        """
        # 确定 past 长度
        if past_key_values is None:
            past_length = 0
        elif isinstance(past_key_values, MinimindPastKeyValues):
            # 取任一非空 MLA 缓存的序列长度作为 past_length
            past_length = 0
            for k in past_key_values.mla_keys:
                if k is not None:
                    past_length = k.shape[1]
                    break
        else:
            # HF 4.x 首步可能传空 DynamicCache
            try:
                past_length = past_key_values.get_seq_length()
            except Exception:
                past_length = 0

        # 仅在 decode 阶段切片 input_ids（保留 prefill 全序列）
        if past_length > 0 and input_ids.shape[1] > 1:
            input_ids = input_ids[:, past_length:]
            # attention_mask 由 HF 自动维护（长度 = past + new），无需手动改

        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": True,
        }


# 注册到 Auto* 类（ms-swift / verl 通过 auto_map 加载自定义架构所需）
MinimindConfig.register_for_auto_class("AutoConfig")
MinimindModel.register_for_auto_class("AutoModel")
MinimindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
