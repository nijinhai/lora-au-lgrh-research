### MVP-1 架构设计（Architecture Design）

文档版本：v1.0（对应 `spec.md` v1.0，最后更新 2025-10-14）

---

## 1. 总览（Overview）

- 目标：在不引入复杂新机制的前提下，验证“主动注意力 Top‑k 细化 + AU/LoRA + 同层高速路 L‑GRH”是否带来可统计显著的指标提升，以及在指标‑FLOPs 的 Pareto 上优于基线的解。
- 基座：`EleutherAI/pythia-160m`（若与示例配置不一致，以基座原生配置为准）。
- 主干：8 层 Transformer（`d_model=512, n_heads=8, seq_len=512–1024`）。
- 增量模块：
  - AU（Adapter/LoRA，零侵入初始化）；
  - 同层高速路 L‑GRH（`y = x + γ·H(x)`，`γ=0` 初始化）。
- 主动注意力：两相前向（coarse → refine），Top‑k 掩码决定细化开关。
- 训练范式：RSFT（验证器增强），无 RL/DPO。

---

## 2. 系统组件（Components）

### 2.1 Backbone（Transformer）
- 标准 Decoder-only Transformer，残差 + LayerNorm 拓扑：
  - `h' = LayerNorm(h + MultiHeadAttention(h))`
  - `h_out = LayerNorm(h' + FFN(h'))`
- 配置参考：
  - `d_model = 512, n_layers = 8, n_heads = 8, d_ff = 2048, dropout = 0.1`。

### 2.2 抽象层 AU（LoRA/Adapter）
- 统一接口：`ĥ_ℓ = Modulator(h_ℓ, z)`，以 LoRA 或 Adapter 实现。
- **LoRA-AU**：`ΔW = (α/r)·B·A`
  - 初始化：`B=0`（保证初始前向不变），`α>0`（如 `α=4`，**不可为 0**）。
  - `A ~ N(0, σ²)`（小方差高斯）。
- 插槽（Pythia/GPT‑NeoX 语义）：
  - `attention.query_key_value`
  - `attention.dense`
  - `mlp.dense_h_to_4h`
  - `mlp.dense_4h_to_h`
- 层位：第 3、6 层（`layer_idx in [2, 5]`）。

### 2.3 同层高速路 L‑GRH
- 公式：`y = x + γ·H(x)`，`γ=0` 初始化，保留恒等梯度通路（`∂y/∂x|_{γ=0}=1`）。
- `H(x)` 备选：
  - A：加宽 MLP（`d → 1.5d → d`）。
  - B：额外注意力头（例：`n_heads=2`）。
- 插入点：与 AU 同层，位于该层 FFN 残差加法前注入，保持标准残差拓扑。

### 2.4 主动注意力（Active Attention）

**同参补算（Parameter Sharing）**：
- **coarse 与 refine 共享同一套权重**，coarse 仅通过门控跳过部分计算，不引入第二套权重。
- MVP-1 在 Pythia 上先用**模块开关**实现 coarse（如：不开 AU/GRH、FFN 半宽），**不做 kernel 级减头**（GPT-NeoX 的 QKV 融合使真减头实现复杂）。
- FLOPs 降低以**逻辑 FLOPs** 计（实测延迟未必线性改善）。

**两相前向**：
- **Coarse**：跳过 AU/L-GRH 模块，得到 `logits_coarse` 与惊讶度 `e`；
- **Refine**：依据 Top‑k 掩码 `M` 仅在被选 token 位置开启 AU + L‑GRH，得到 `logits_refine`，再按掩码合成 `logits_final`。

**掩码策略**：
- 固定比例 `ρ=0.10`；
- 带滞回：`p_high = 1-ρ`，`p_low = 1-ρ-Δp`（`Δp=0.05`）；
- 最小驻留：`min_dwell = 8–16` steps。

### 2.5 验证器（Verifiers）
- 任务 A：HTML→JSON 抽取（JSON Schema + 字段一致性）。
- 任务 B：代码题（pytest 沙箱，限时/限资源/无网）。

---

## 3. 数据流与执行路径（Dataflow）

### 3.1 训练主循环
1. **Coarse 前向**：以轻配置执行前向（跳过 AU/L-GRH），产出 `logits_coarse`；计算惊讶度 `e`。
2. **生成 Top‑k 掩码 `M`**：按样本选择比例 `ρ=0.10`，应用滞回与最小驻留。
3. **Refine 前向**：在 `M=True` 的 token 上开启 AU 与 L‑GRH，得到 `logits_refine`。
4. **合成**（带形状广播）：
   ```
   logits_final = M ⊙ logits_refine + (1-M) ⊙ logits_coarse
   其中 M ∈ {0,1}^(B×T×1)，最后一维广播到 vocab 维
   ```
5. **验证器判定**：
   - 有标：直接 `CE(logits_final, gold)`；可选对未通过样本跳过/修复。
   - 无标：采样 `k=2` 候选，取通过者作为监督目标；无通过则跳过样本。
6. **反传与优化**：FP16 autocast + GradScaler；8‑bit Adam；梯度累积至有效批。

### 3.2 推理路径
- 默认仅执行 Coarse 或按固定 `ρ` 的 Refine；以复现实验的延迟与指标为主，不保证立即加速（逻辑 FLOPs 可能下降但延迟不一定线性改善）。

---

## 4. 算法与约束（Algorithms & Constraints）

### 4.1 按 token 的增量门控（可微实现）

**LoRA-AU**（按 token 门控增量）：
```
h_out = W·h + M ⊙ ((α/r)·B·A·h)
```
- 权重全局共享，增量只在被选 token 生效（`M=True` 的位置）。

**L-GRH**（按 token 门控高速路）：
```
y = x + M ⊙ (γ·H(x))
```
- 同样按 token 掩码，保证未被选位置恒等通路。

### 4.2 初始化约束

- **零侵入初始化**：`B=0` 和 `γ=0` 确保初始前向与 baseline 完全一致。
- **LoRA 缩放因子**：`α>0`（如 `α=4`），**不可设为 0 或极小值**（如 1e-3），否则早期学习被乘零抑制。
- **固定预算**：`mean(M)=ρ`，由 Top‑k 机制保证，无需稀疏损失。
- **数值稳定性**：梯度裁剪 `max_grad_norm=1.0`；FP16 范围内数值安全。

---

## 5. 配置与超参（Config）

- 优化器：AdamW 8bit（`lr=3e-4, betas=(0.9,0.999), weight_decay=0.01, eps=1e-8`）。
- 学习率：warmup 500，cosine 调度，`total_steps≈10000`（示例）。
- 批与精度：`batch_size=1–2`，`grad_accum=16–32`，`effective_batch≈32`，FP16。
- AU/L‑GRH：`lora_rank=4–8, lora_alpha=4, lora_B_init=0, gamma_init=0, gamma_lr=1e-3`。
- 主动注意力：`ρ=0.10, Δp=0.05, min_dwell_steps=8–16`。

---

## 6. 评测与 A/B（Evaluation）

- 任务指标：Accuracy / Pass@1（JSON 抽取可含 F1；可选 ECE）。
- 计算指标：FLOPs（逻辑）、延迟（均值/P95/P99）、显存峰值。
- 行为指标：门控占比、开关频率、AU 激活率。
- 稳定指标：NaN 计数、梯度范数统计、损失曲线平滑度。
- A/B：Baseline（无 AU/L‑GRH，全集算） vs Treatment（两相 + Top‑k + AU/L‑GRH）。
- 统计：Wilcoxon 符号秩检验，`p<0.05` 视为显著；输出 uplift 与 Pareto 曲线。

---

## 7. 实施里程碑（Milestones）

1) Baseline：纯 Transformer 与训练循环跑通，产出第一条指标。

2) AU + L‑GRH：两处 LoRA‑AU 与同层高速路接入（`γ=0` 起步），验证初始前向一致与可训练性。

3) Top‑k + RSFT：完成两相前向、掩码细化与验证器采样；输出 uplift 与 Pareto，形成 PoC v0 小结。

---

## 8. 复现与输出（Reproducibility）

- 一键脚本：`reproduce.sh` 产出 `results.json` 与曲线图（PNG/PDF）。

### 8.1 成功标准（Definition of Done）

**功能性**：
- [ ] 训练循环可运行，无 NaN/Inf。
- [ ] 验证器正确过滤样本。
- [ ] Top-k 细化逻辑正确触发。

**性能指标**：
- [ ] 至少一个任务上开启细化的中位 uplift 显著（`p<0.05`）。
- [ ] 存在优于 baseline 的 Pareto 点。
- [ ] 推理 P95 延迟抖动 < 15%，训练无 NaN。

**断言测试三件套**（写入集成测试）：
1. **初始不变性**：`B=0, γ=0` → `||logits_final - logits_baseline|| ≤ 1e-6`
2. **ρ=0/1 等价性**：
   - `ρ=0` → `logits_final == logits_coarse`
   - `ρ=1` → `logits_final == logits_refine`
3. **梯度可达**：训练若干 step 后 `||ΔW|| > 0` 且 `|γ| > 0`

**可复现性**：
- [ ] `reproduce.sh` 一键运行。
- [ ] 输出 `results.json` 包含所有指标。
- [ ] 生成 Pareto 曲线图（PNG/PDF）。

---

## 9. 目录结构建议（Project Layout）

```
ai_poc/
  docs/
    ARCHITECTURE.md
  src/
    models/
      backbone.py           # Transformer 主干
      lora_au.py            # LoRA‑AU 模块
      lgrh.py               # 同层高速路 H(x) 与 γ 门控
      active_attention.py   # 两相前向与掩码逻辑
    tasks/
      json_extraction/
        schema.json
        dataset.py
        verifier.py         # JSON Schema + 业务一致性
      code_problems/
        tests/
        sandbox.py          # pytest 沙箱封装
        verifier.py
    training/
      loop.py               # 训练主循环（coarse→refine→loss）
      rsft.py               # 采样与验证逻辑
      utils.py
    eval/
      metrics.py            # 指标汇总与 Pareto 计算
      ab_test.py            # A/B 与显著性检验
      plot_pareto.py        # 曲线绘制
  scripts/
    reproduce.sh
    run_train.sh
    run_eval.sh
  configs/
    default.yaml            # 超参与开关项
```

说明：目录用于指导实现与复现，不约束具体语言/框架；命名以清晰职责为优先。

---

## 10. 风险与边界（Risks & Limitations）

- 延迟不一定随逻辑 FLOPs 降低而线性下降；Top‑k 分支/掩码存在常数开销。
- `γ=0` 与 `B=0` 的零侵入初始化是安全前提，务必在集成测试中校验初始前向一致性。
- 1660 显卡资源受限，需关注 batch/seq_len 的可运行性与稳定性。


