"""Minimind 0.8B MoE 模型框架验证脚本 (v5.0: LatentMoE 单线架构)。

验证：
  1. 配置加载 + 模型实例化
  2. 参数量是否接近 ~826M，激活参数量 ~473M
  3. 前向传播 (train mode, batch=2, seq=128)
  4. 反向传播 + 梯度检查
  5. KV cache 前向 (prefill) + 增量解码 (decode T=1)
  6. generate() 自动回归
  7. gradient_checkpointing 开关
  8. LatentMoE 路由正确性（复现 softmax(logits/T) 组合权重 + z-loss）
  9. 双模式推理切换 (thinking ↔ non-thinking ↔ 训练态恢复)
 10. 路由温度退火 (1.2 → 0.6，训练态同步 / 推理态不干扰)
"""
import os
import sys
import time

# 项目根目录与 model 目录均加入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.join(_PROJECT_ROOT, "model_08b")
sys.path.insert(0, _MODEL_DIR)
sys.path.insert(0, _PROJECT_ROOT)

import torch

# mm_train 的 PyTorch 2.8 + cuDNN 9.10 在 A100 上无法为 BF16 depthwise Conv1d
# 的连续 prefill → decode 路径加载 engines 子库；禁用 cuDNN 后由 ATen CUDA 内核执行。
if torch.cuda.is_available():
    torch.backends.cudnn.enabled = False

from configuration_minimind import MinimindConfig
from modeling_minimind import MinimindForCausalLM

# 模型代码目录（供 AutoConfig/AutoModelForCausalLM 用 auto_map 加载）
# 验证 0.8B 配置: MINIMIND_MODEL_DIR=<root>/model_08b python verify_model.py
MODEL_PATH = os.environ.get("MINIMIND_MODEL_DIR", _MODEL_DIR)

# v5.0 LatentMoE 参数量目标：~826M（允许 ±2% 实现差异）
TARGET_PARAM_TOTAL = 826_000_000
PARAM_TOLERANCE = 0.02  # 2%


def fmt_num(n: int) -> str:
    if n >= 1e9:
        return f"{n/1e9:.3f}B"
    if n >= 1e6:
        return f"{n/1e6:.3f}M"
    if n >= 1e3:
        return f"{n/1e3:.3f}K"
    return str(n)


def section(title: str):
    print(f"\n{'='*70}\n {title}\n{'='*70}")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "scripts/verify_model.py requires a CUDA environment with FLA kernels; "
            "run it on wg-4-9 in the mm_train environment"
        )
    section("1. 加载配置 + 实例化模型")
    cfg = MinimindConfig.from_pretrained(MODEL_PATH)
    print(f"  layers_per_block = {cfg.layers_per_block}")
    print(f"  experts = {cfg.num_experts} (top-{cfg.num_experts_per_tok}) + {cfg.num_shared_experts} shared")
    print(f"  d_latent = {cfg.moe_d_latent} (d_model/2 = {cfg.hidden_size // 2})")
    print(f"  z_loss_coeff = {cfg.moe_router_z_loss_coeff}, route_temp = {cfg.moe_router_temperature}")
    print(f"  expert_dropout = {cfg.moe_expert_dropout}, quantile_steps = {cfg.moe_quantile_balancing_steps}")
    print(f"  rms_aggregation = {cfg.moe_rms_aggregation}")
    print(f"  inference_mode = {cfg.inference_mode}")
    print(f"  layer types: " + ", ".join(
        f"L{i}:{'KDA' if cfg.is_kda_layer(i) else 'MLA'}" for i in range(cfg.num_hidden_layers)
    ))
    assert sum(cfg.is_kda_layer(i) for i in range(cfg.num_hidden_layers)) == 18
    assert sum(not cfg.is_kda_layer(i) for i in range(cfg.num_hidden_layers)) == 6
    assert cfg.num_experts == 8, f"v5.0 需要 8 个路由专家, got {cfg.num_experts}"
    assert cfg.moe_d_latent == cfg.hidden_size // 2, "d_latent 必须为 d_model/2"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"  device={device} dtype={dtype}")

    t0 = time.time()
    model = MinimindForCausalLM(cfg).to(device=device, dtype=dtype)
    model.train()
    print(f"  实例化耗时 {time.time()-t0:.2f}s")

    section("2. 参数量统计")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量:    {fmt_num(total)} ({total:,})")
    print(f"  可训练参数:  {fmt_num(trainable)}")
    lo = int(TARGET_PARAM_TOTAL * (1 - PARAM_TOLERANCE))
    hi = int(TARGET_PARAM_TOTAL * (1 + PARAM_TOLERANCE))
    assert lo <= total <= hi, (
        f"参数量超出目标范围 [{fmt_num(lo)}, {fmt_num(hi)}]: {fmt_num(total)}"
    )
    print(f"  目标 ~826M ±2%: 通过 ✓ (范围 [{fmt_num(lo)}, {fmt_num(hi)}])")
    assert model.lm_head.weight is model.model.embed_tokens.weight, "词嵌入未共享"

    # ===== 激活参数分析 =====
    # MoE 模式: 每 token 激活参数 = 共享专家 + top-k 路由专家
    per_expert = cfg.hidden_size * cfg.moe_intermediate_size * 3  # gate+up+down
    ff_activated = (cfg.num_shared_experts + cfg.num_experts_per_tok) * per_expert * cfg.num_hidden_layers
    print(f"  LatentMoE FFN 每 token 激活参数: {fmt_num(ff_activated)}")
    # 全模型激活参数（含注意力与 embedding）= 总参数 - 未激活路由专家
    inactive_routed = (cfg.num_experts - cfg.num_experts_per_tok) * per_expert * cfg.num_hidden_layers
    n_activated = total - inactive_routed
    print(f"  全模型每 token 激活参数: {fmt_num(n_activated)} (目标 ~473M)")
    activation_ratio = n_activated / total
    print(f"  激活率: {activation_ratio:.1%} (目标 ~57%)")

    # 各子模块参数量
    def report(name, module):
        n = sum(p.numel() for p in module.parameters())
        print(f"    {name:30s} {fmt_num(n):>10s}")

    print("  分模块:")
    report("embed_tokens", model.model.embed_tokens)
    report("attn_res", model.model.attn_res)
    report("norm", model.model.norm)
    report("lm_head (tied)", model.lm_head)
    for i, layer in enumerate(model.model.layers):
        lt = "KDA" if layer.is_kda else "MLA"
        report(f"layer.{i:02d} ({lt}/LatentMoE)", layer)

    section("3. 前向传播 (train mode)")
    torch.manual_seed(42)
    B, T = 2, 128
    input_ids = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    labels = input_ids.clone()
    attention_mask = torch.ones(B, T, device=device, dtype=torch.long)
    # 制造一些 padding
    attention_mask[:, -8:] = 0
    labels[:, -8:] = -100

    t0 = time.time()
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
    )
    print(f"  forward 耗时 {time.time()-t0:.3f}s")
    print(f"  logits shape = {tuple(out.logits.shape)}  期望 ({B}, {T}, {cfg.vocab_size})")
    assert out.logits.shape == (B, T, cfg.vocab_size), "logits shape 不匹配"
    assert out.loss is not None, "loss 为 None"
    assert torch.isfinite(out.loss), f"loss 非有限: {out.loss}"
    print(f"  loss = {out.loss.item():.4f} (含 z-loss 辅助损失)")

    # 验证 z-loss 辅助损失
    aux = model.model.get_aux_loss()
    if aux is not None:
        print(f"  z-loss 辅助损失 = {aux.item():.6f} (coeff={cfg.moe_router_z_loss_coeff} × 24层)")

    section("4. 反向传播")
    t0 = time.time()
    out.loss.backward()
    print(f"  backward 耗时 {time.time()-t0:.3f}s")
    # 抽查若干参数的梯度
    grad_check_items = [
        ("model.embed_tokens.weight", model.model.embed_tokens.weight.grad),
        ("model.layers.0.attn.q_proj.weight", model.model.layers[0].attn.q_proj.weight.grad),
        ("model.layers.0.ffn.gate.weight", model.model.layers[0].ffn.gate.weight.grad),
        ("model.layers.3.attn.W_Q.weight", model.model.layers[3].attn.W_Q.weight.grad),
        ("model.layers.0.ffn.experts.0.gate_proj.weight", model.model.layers[0].ffn.experts[0].gate_proj.weight.grad),
        ("lm_head.weight (tied)", model.lm_head.weight.grad),
    ]
    for name, g in grad_check_items:
        if g is None:
            print(f"    [WARN] {name}: grad is None")
        else:
            print(f"    {name}: grad norm = {g.norm().item():.4f}, shape={tuple(g.shape)}")
    assert all(
        torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.grad is not None
    ), "存在非有限梯度"

    section("5. KV cache prefill (use_cache=True)")
    model.eval()
    with torch.no_grad():
        out_prefill = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        print(f"  prefill logits = {tuple(out_prefill.logits.shape)}")
        pkv = out_prefill.past_key_values
        print(f"  past_key_values 类型: {type(pkv).__name__}")
        # KDA 层应有状态，MLA 层应有 c_KV
        for i, layer in enumerate(model.model.layers):
            if layer.is_kda:
                s = pkv.kda_states[i]
                recurrent = None if s is None else s["recurrent_state"]
                conv = None if s is None else s["conv_state"][0]
                print(
                    f"    L{i:02d} (KDA) recurrent: "
                    f"{None if recurrent is None else tuple(recurrent.shape)}, "
                    f"conv: {None if conv is None else tuple(conv.shape)}"
                )
                assert recurrent is not None and recurrent.shape == (
                    B, cfg.num_attention_heads, cfg.head_dim, cfg.head_dim
                )
                assert conv is not None and conv.shape[0] == B
            else:
                k = pkv.mla_keys[i]
                print(f"    L{i:02d} (MLA) c_kv : {None if k is None else tuple(k.shape)}")
                assert k is not None and k.shape == (B, T, cfg.mla_kv_lora_rank)

    section("6. 增量解码 (T=1, 复用 cache)")
    with torch.no_grad():
        next_tok = input_ids[:, -1:]
        next_mask = torch.ones(B, 1, device=device, dtype=torch.long)
        out_dec = model(
            input_ids=next_tok,
            attention_mask=next_mask,
            past_key_values=pkv,
            use_cache=True,
        )
        print(f"  decode logits = {tuple(out_dec.logits.shape)}  期望 ({B}, 1, {cfg.vocab_size})")
        assert out_dec.logits.shape == (B, 1, cfg.vocab_size)

    section("7. generate() 自动回归")
    model.eval()
    prompts = torch.tensor(
        [[1, 100, 200, 300, 400, 500, 600, 700]],
        device=device, dtype=torch.long,
    )
    with torch.no_grad():
        t0 = time.time()
        gen = model.generate(
            input_ids=prompts,
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
        )
        dt = time.time() - t0
    print(f"  生成 {gen.shape[-1] - prompts.shape[-1]} 新 tokens, 耗时 {dt:.3f}s")
    print(f"  input:      {prompts[0].tolist()}")
    print(f"  generated:  {gen[0].tolist()}")

    section("8. gradient_checkpointing 开关")
    model.gradient_checkpointing_enable()
    model.train()
    out_gc = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
    out_gc.loss.backward()
    print(f"  GC forward+backward OK, loss = {out_gc.loss.item():.4f}")
    model.gradient_checkpointing_disable()

    section("9. LatentMoE 路由正确性")
    moe = model.model.layers[0].ffn
    moe.eval()
    # 临时关闭 expert dropout 和 bias 更新以复现路由
    orig_dropout = moe.expert_dropout
    orig_use_bias = moe.use_router_bias
    moe.expert_dropout = 0.0
    moe.use_router_bias = False
    with torch.no_grad():
        x = torch.randn(4, 6, cfg.hidden_size, device=device, dtype=dtype)
        out = moe(x)
        # 1) 输出形状
        assert out.shape == x.shape, f"LatentMoE 输出形状 {out.shape} != 输入 {x.shape}"
        # 2) 路由选择：top-k 个专家编号可复现
        flat_x = x.view(-1, cfg.hidden_size)
        logits = moe.gate(flat_x)
        temp = moe.router_temperature
        scaled_logits = logits / temp
        routing_weights = torch.softmax(scaled_logits, dim=-1)
        sel_logits = scaled_logits + moe.expert_bias.to(scaled_logits.dtype)
        k = min(moe.num_experts_per_tok, moe.num_experts)
        _, topk_idx = torch.topk(sel_logits, k=k, dim=-1)
        # 手动复现组合权重 softmax(scaled_logits) 与实现一致
        expected_w = torch.gather(routing_weights, -1, topk_idx)
        # 逐专家重算路由输出（与实现一致：仅对选中 token 执行，真稀疏）
        expected = torch.zeros_like(flat_x)
        for e in range(cfg.num_experts):
            mask = (topk_idx == e).any(dim=-1)
            if mask.any():
                w = torch.where(topk_idx == e, expected_w, torch.zeros_like(expected_w)).sum(-1)
                expected[mask] = expected[mask] + w[mask].unsqueeze(-1) * moe.experts[e](flat_x[mask])
        # 共享专家
        for esh in moe.shared_experts:
            expected = expected + esh(flat_x)
        # RMSNorm 聚合
        if moe.aggregation_norm is not None:
            expected = moe.aggregation_norm(expected)
        expected = expected.view_as(out)
        diff = (out - expected).abs().max().item()
        print(f"  LatentMoE 输出形状 {tuple(out.shape)} ✓")
        print(f"  路由 top-{k} 索引: {topk_idx[:3].tolist()}")
        print(f"  路由温度: {temp}")
        print(f"  与手动复现最大误差: {diff:.2e} (应 ≈0)")
        assert diff < 1e-3, f"LatentMoE 路由权重复现不一致, max diff={diff}"
    # 恢复
    moe.expert_dropout = orig_dropout
    moe.use_router_bias = orig_use_bias

    section("10. 双模式推理切换 (thinking ↔ non-thinking)")
    model.eval()
    with torch.no_grad():
        layer0 = model.model.layers[0]
        # 构造后训练态温度应保持 moe_router_temperature=1.2（不被推理模式覆盖）
        assert abs(layer0.ffn.router_temperature - cfg.moe_router_temperature) < 1e-6, (
            f"构造后训练态温度应为 {cfg.moe_router_temperature}, got {layer0.ffn.router_temperature}"
        )
        print(f"  构造后训练态温度 = {layer0.ffn.router_temperature} (未被推理模式覆盖) ✓")

        # 切换到 non-thinking 模式
        model.set_inference_mode("non-thinking")
        assert model.inference_mode == "non-thinking"
        assert layer0.ffn.num_experts_per_tok == cfg.non_thinking_experts_per_tok, "non-thinking Top-k 不正确"
        assert abs(layer0.ffn.router_temperature - cfg.non_thinking_router_temperature) < 1e-6, "non-thinking 路由温度不正确"
        if layer0.is_kda:
            assert layer0.attn.allow_neg_eigval == False, "non-thinking KDA neg_eigval 应为 False"
        print(f"  non-thinking: Top-{layer0.ffn.num_experts_per_tok}, temp={layer0.ffn.router_temperature}, neg_eigval={layer0.attn.allow_neg_eigval}")
        # 前向验证
        out_nt = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        print(f"  non-thinking forward OK, logits={tuple(out_nt.logits.shape)}")

        # 切换回 thinking 模式
        model.set_inference_mode("thinking")
        assert model.inference_mode == "thinking"
        assert layer0.ffn.num_experts_per_tok == cfg.thinking_experts_per_tok, "thinking Top-k 不正确"
        assert abs(layer0.ffn.router_temperature - cfg.thinking_router_temperature) < 1e-6, "thinking 路由温度不正确"
        if layer0.is_kda:
            assert layer0.attn.allow_neg_eigval == True, "thinking KDA neg_eigval 应为 True"
        print(f"  thinking: Top-{layer0.ffn.num_experts_per_tok}, temp={layer0.ffn.router_temperature}, neg_eigval={layer0.attn.allow_neg_eigval}")
        # 前向验证
        out_t = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        print(f"  thinking forward OK, logits={tuple(out_t.logits.shape)}")

        # 恢复训练态
        model.set_inference_mode(None)
        assert model.inference_mode is None
        assert layer0.ffn.num_experts_per_tok == cfg.num_experts_per_tok, "训练态 Top-k 应为 config 默认值"
        if layer0.is_kda:
            assert layer0.attn.allow_neg_eigval == cfg.kda_allow_neg_eigval, "训练态 neg_eigval 应恢复 config 默认值"
        print(f"  训练态恢复: Top-{layer0.ffn.num_experts_per_tok}, temp={layer0.ffn.router_temperature}, neg_eigval={layer0.attn.allow_neg_eigval}")

    section("11. 路由温度退火 (1.2 → 0.6)")
    model.train()
    total_steps = 55000
    t0 = model.update_router_temperature(0, total_steps)
    t_mid = model.update_router_temperature(total_steps // 2, total_steps)
    t_end = model.update_router_temperature(total_steps, total_steps)
    print(f"  step=0:      temp={t0:.4f} (期望 {cfg.moe_router_temperature})")
    print(f"  step=mid:    temp={t_mid:.4f} (期望 {(cfg.moe_router_temperature + cfg.moe_router_temperature_min) / 2})")
    print(f"  step=end:    temp={t_end:.4f} (期望 {cfg.moe_router_temperature_min})")
    assert abs(t0 - cfg.moe_router_temperature) < 1e-6, "退火起始温度不正确"
    assert abs(t_mid - (cfg.moe_router_temperature + cfg.moe_router_temperature_min) / 2) < 1e-6, "退火中点温度不正确"
    assert abs(t_end - cfg.moe_router_temperature_min) < 1e-6, "退火终止温度不正确"
    # 训练态下 forward 实际使用的温度应同步更新
    assert abs(model.model.layers[0].ffn.router_temperature - t_end) < 1e-6, "训练态 forward 温度未同步退火"
    # 推理模式下退火不应干扰推理温度
    model.eval()
    model.set_inference_mode("thinking")
    model.update_router_temperature(total_steps // 4, total_steps)
    assert abs(model.model.layers[0].ffn.router_temperature - cfg.thinking_router_temperature) < 1e-6, "推理模式下退火不应覆盖推理温度"
    print(f"  推理模式下退火不干扰推理温度 ✓")
    model.set_inference_mode(None)
    model.train()

    section("全部验证通过 ✓")
    print(f"  最终参数量: {fmt_num(total)} (目标 ~826M)")
    print(f"  激活参数量: {fmt_num(n_activated)} (目标 ~473M, 激活率 {activation_ratio:.1%})")
    print(f"  双模式推理: thinking/non-thinking 切换验证通过 ✓")


if __name__ == "__main__":
    main()
