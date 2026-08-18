"""Minimind 0.8B MoE model configuration (v5.0 单线架构).

融合架构 (KDA + MLA + AttnRes + LatentMoE)，对应 minimind-05b-plan.html v5.0 第 02 节。
KDA:MLA = 3:1 混合，每 4 层为一个宏循环（3 层 KDA + 1 层 MLA），NoPE。

LatentMoE (唯一 FFN 形态):
  - 8 个路由专家 Top-2 + 1 个共享专家，每 token 激活 3/9 专家
  - 半宽潜在空间 d_latent = d_model/2 = 640（Kimi K3 半宽投影设计）
  - SiTU-GLU 激活（softcap 限制幅值，β1=4, β2=25）
  - 稳定性设计：路由 z-loss + 路由温度退火 + Quantile Balancing + 专家 dropout + RMSNorm 聚合
  - 无辅助损失负载均衡：可学习 selection bias 调节 Top-k 选择（借鉴 DeepSeek-V3）

双模式推理 (thinking / non-thinking):
  - thinking: Top-2 + 共享专家, 路由温度 0.6, KDA allow_neg_eigval=true
  - non-thinking: Top-1 + 共享专家, 路由温度 1.0, KDA allow_neg_eigval=false
"""
from typing import Optional

from transformers import PretrainedConfig


class MinimindConfig(PretrainedConfig):
    model_type = "minimind"

    def __init__(
        self,
        # ===== 基础架构 (v5.0: d_model 1280, vocab 96K, heads 20) =====
        vocab_size: int = 96000,
        hidden_size: int = 1280,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 20,
        num_kv_heads: int = 20,
        head_dim: int = 64,
        # KDA:MLA 3:1 混合：每 kda_every 层中前 (kda_every - 1) 层为 KDA，最后 1 层为 MLA
        kda_every: int = 4,
        # MLA 潜在压缩维度 d_c (96 → 128, 全局检索精度提升)
        mla_kv_lora_rank: int = 128,
        # KDA 短卷积核 (改进路线 P0: 4 → 7, 当前保持 4)
        kda_conv_size: int = 4,
        # KDA 衰减系数初始化范围（A_log 初始化为 uniform(log(min), log(max))）
        kda_a_log_min: float = 1.0,
        kda_a_log_max: float = 16.0,
        # KDA 是否允许负特征值（长程记忆）— 双模式架构级差异点
        # thinking 模式开启, non-thinking 模式关闭; 默认 true (训练态)
        kda_allow_neg_eigval: bool = True,
        # KDA chunk 大小（训练态 chunkwise 并行）
        kda_chunk_size: int = 64,
        # Attention Residuals (3 块 × 8 层, low_rank 16)
        attn_res_num_blocks: int = 3,
        attn_res_low_rank: int = 16,
        attn_res_scale: float = 0.1,
        # ===== LatentMoE (唯一 FFN, v5.0) =====
        # 路由专家数（不含共享专家）: 4 → 8
        num_experts: int = 8,
        # 每 token 激活的路由专家数（Top-k）— thinking 模式默认值
        num_experts_per_tok: int = 2,
        # 共享专家数（每 token 必经）
        num_shared_experts: int = 1,
        # 半宽潜在空间维度 d_latent (= d_model/2 = 640, Kimi K3 半宽投影)
        moe_d_latent: int = 640,
        # 每个路由专家的 FFN 中间维度 (= d_latent, 专家在半宽空间计算)
        moe_intermediate_size: int = 640,
        # 共享专家的 FFN 中间维度 (= d_latent)
        shared_expert_intermediate_size: int = 640,
        # SiTU-GLU softcap 系数：SiTU(x)=β1·tanh(x/β1)·σ(x)，up 分支 softcap(x;β2)
        situ_beta1: float = 4.0,
        situ_beta2: float = 25.0,
        # 无辅助损失负载均衡：可学习 selection bias
        moe_router_bias: bool = True,
        moe_router_bias_update_rate: float = 1e-3,
        # 路由 z-loss 系数 (抑制路由 logits 无界增长)
        moe_router_z_loss_coeff: float = 0.001,
        # 路由温度（训练态退火起始值 1.2 → 退火至 0.6）
        moe_router_temperature: float = 1.2,
        moe_router_temperature_min: float = 0.6,
        # 专家 dropout (训练态随机丢弃选中专家的概率)
        moe_expert_dropout: float = 0.05,
        # Quantile Balancing 校准步频（每 N 步校准 expert_bias）
        moe_quantile_balancing_steps: int = 100,
        # RMSNorm 聚合 (Top-k 专家输出经 RMSNorm 加权合并)
        moe_rms_aggregation: bool = True,
        # ===== 双模式推理 (thinking / non-thinking) =====
        # thinking 模式: Top-2 + 共享, 路由温度 0.6
        thinking_experts_per_tok: int = 2,
        thinking_router_temperature: float = 0.6,
        # non-thinking 模式: Top-1 + 共享, 路由温度 1.0
        non_thinking_experts_per_tok: int = 1,
        non_thinking_router_temperature: float = 1.0,
        # 当前推理模式 ("thinking" / "non-thinking")；None 表示训练态。
        # 仅作部署元数据：模型构造时不会应用该模式（训练态温度/Top-k/neg_eigval
        # 保持 config 默认值），推理部署时通过 model.set_inference_mode() 显式切换。
        inference_mode: Optional[str] = "thinking",
        # ===== 通用 =====
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        max_position_embeddings: int = 8192,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        # 注意力后端："sdpa" 在 CUDA bf16 下自动派发 Flash-Attention 内核；"eager" 为回退
        attn_implementation: str = "sdpa",
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kda_every = kda_every
        self.mla_kv_lora_rank = mla_kv_lora_rank
        self.kda_conv_size = kda_conv_size
        self.kda_a_log_min = kda_a_log_min
        self.kda_a_log_max = kda_a_log_max
        self.kda_allow_neg_eigval = kda_allow_neg_eigval
        self.kda_chunk_size = kda_chunk_size
        self.attn_res_num_blocks = attn_res_num_blocks
        self.attn_res_low_rank = attn_res_low_rank
        self.attn_res_scale = attn_res_scale
        # LatentMoE
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.moe_d_latent = moe_d_latent
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.situ_beta1 = situ_beta1
        self.situ_beta2 = situ_beta2
        self.moe_router_bias = moe_router_bias
        self.moe_router_bias_update_rate = moe_router_bias_update_rate
        self.moe_router_z_loss_coeff = moe_router_z_loss_coeff
        self.moe_router_temperature = moe_router_temperature
        self.moe_router_temperature_min = moe_router_temperature_min
        self.moe_expert_dropout = moe_expert_dropout
        self.moe_quantile_balancing_steps = moe_quantile_balancing_steps
        self.moe_rms_aggregation = moe_rms_aggregation
        # 双模式
        self.thinking_experts_per_tok = thinking_experts_per_tok
        self.thinking_router_temperature = thinking_router_temperature
        self.non_thinking_experts_per_tok = non_thinking_experts_per_tok
        self.non_thinking_router_temperature = non_thinking_router_temperature
        self.inference_mode = inference_mode
        # 通用
        self.rms_norm_eps = rms_norm_eps
        self.tie_word_embeddings = tie_word_embeddings
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.attn_implementation = attn_implementation
        # architectures 字段：ms-swift / transformers AutoModelForCausalLM 依赖
        kwargs.setdefault("architectures", ["MinimindForCausalLM"])
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def layers_per_block(self) -> int:
        """AttnRes 每个 block 的层数。"""
        return self.num_hidden_layers // self.attn_res_num_blocks

    def is_kda_layer(self, layer_idx: int) -> bool:
        """layer_idx 从 0 起。每个 kda_every 循环里前 (kda_every - 1) 层是 KDA。"""
        return (layer_idx % self.kda_every) != (self.kda_every - 1)

    def block_id_for_layer(self, layer_idx: int) -> int:
        return layer_idx // self.layers_per_block
