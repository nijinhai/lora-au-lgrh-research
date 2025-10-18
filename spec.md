### MVP-1 公式与定义规范（spec）

— 仅包含 MVP-1 中“需要实现/对齐”的数学定义与默认约定，不引入超出文档的新设计 —

#### 范围与模块
- 主干：8 层 Transformer（d_model=512, heads=8, seq_len=512–1024）
- 抽象层（AU）：Adapter/LoRA（两处插槽），“增量=0 初始化”（初始前向不变）
- 同层高速路：L-GRH（与 AU 同层）
- 主动注意力：两相前向 + Top‑k 细化（固定预算起步）
- 验证器增强 LM：RSFT（k=2）
- 基座模型：EleutherAI/pythia-160m（SFT 起点；采用其原生超参；若与本文示例配置不一致，以基座为准）

#### 记号与默认值
- 令输入表示为 x，经过模块后的输出为 y。
- 细化选择比例 ρ（rho，Top‑k 比例）：ρ = 0.10（10%）。
- LoRA 秩：r（瓶颈维度，如 r=4–8）。
- L‑GRH 门控系数：\(\gamma\)，初始化 \(\gamma = 0\)。
- 惊讶度（teacher forcing）：\( e_i = -\log \text{softmax}(\text{logits}_i)[\text{gold}_i] \)。

### 1) 同层高速路 L‑GRH（与 AU 同层）
- 形式：\( y = x + \gamma \cdot H(x) \)
  - 初始化：\( \gamma = 0 \)（前向零影响，保留恒等梯度通路）。
  - \( H(x) \) 可由“加宽 MLP / 更大头数”的小模块实现（具体形态在实现中确定）。

### 2) 主动注意力：两相前向 + Top‑k 细化
- 粗前向（coarse）：
  - 同一套权重，仅激活部分头/通道（门控/掩码），得到 logits_coarse。
  - 计算惊讶度（teacher forcing）：\( e_i = -\log \text{softmax}(\text{logits}_i)[\text{gold}_i] \)。
- 选取 Top‑k：
  - 按样本内选取 Top‑ρ% 的 token，比例 \( \rho = 0.10 \)。
  - 滞回：p_high = 1-ρ、p_low = 1-ρ-Δp（Δp=0.05），进入用 p_high、保持用 p_low。
- 细化前向（refine）：
  - 在掩码位置补算所有头/通道并开启 AU + L‑GRH。
- 预算策略（MVP‑1 起步）：
  - 采用固定预算（固定 \( \rho=0.10 \) ），不做对偶/自适应。

### 3) 验证器增强 LM（RSFT）
- 训练目标（两种模式）：
  - **有标数据**：直接 \( L = \mathrm{CE}(\text{logits}_\text{final}, \text{gold\_labels}) \)；可选：金标不通过验证器则跳过/修复。
  - **无标数据**：采样 \(k=2\) 个候选，if verifier_pass: \( L = \mathrm{CE}(\text{logits}_\text{final}, \text{accepted\_candidate}) \)
- 不引入 RL/DPO。

### 4) 训练循环（逻辑定义）
- 验证通过时计算损失（见 3) 两种模式），否则跳过该样本。
- 混合精度：FP16 autocast + GradScaler；优化器：8‑bit Adam；
- 梯度累积：累计到 \( \text{global\_batch} \approx 32 \)。

### 5) 评测与 DoD（Definition of Done）
- 任务与计算：
  - 任务指标：准确率/Pass@1。
  - 计算指标：平均/95th 延迟、FLOPs、显存。
- 行为与稳定：
  - 行为：门控占比、Top‑k 稳定度（开关次数/100 step）。
  - 稳定：NaN 计数、梯度范数。
- A/B（可选）：隔 batch 关闭“细化”（AU + 高速路）做对照。
  - 若中位提升 \( \le 0 \) 则直接关闭细化。
- DoD 判定：
  - 至少 1 个任务上，开启细化相对“全关”指标显著提升（中位 uplift，\( p<0.05 \)）。
  - 给出一张“指标‑FLOPs” Pareto 曲线，存在优于基线的点。
  - 推理 P95 延迟稳定（抖动 < 15%），训练无 NaN。
  - reproduce.sh 一键复现（产出 results.json 与曲线）。

### 6) 1660 友好默认超参（MVP‑1）
- 精度与优化：FP16 + GradScaler；8‑bit Adam。
- 累积与长度：梯度累积 \( \text{global\_batch} \approx 32 \)；seq_len = 512 起步（可再试 1024）。
- AU/LoRA：rank = 4–8（“增量=0 初始化”确保初始前向不变）。
- L‑GRH：放大倍数 \(\times 1.5\)（具体实现时以模块定义为准）。
- Top‑k：\( r = 0.10 \)（10%）。

### 7) 实施顺序（用于对齐实现阶段目标）
1. 基线：纯 Transformer，任务可跑通，输出第一条指标/延迟。
2. +AU/LoRA 两处 + L‑GRH 同层（\(\gamma=0\) 起步）：验证“开关不变更前向”的性质。
3. +Top‑k 细化 + RSFT（\(k=2\)）：产出 uplift 与 Pareto 曲线 → PoC v0 小结。

# MVP-1 技术规格书（Technical Specification）

## 1. 主干架构（Backbone）

### 1.1 Transformer 配置
```
d_model = 512
n_heads = 8
n_layers = 8
seq_len = 512–1024
d_ff = 2048  (标准 4×d_model)
dropout = 0.1
```

说明：若以预训练基座启动（EleutherAI/pythia-160m），以其原生架构与超参为准；此处数值为从零/示例配置，用于说明结构与接口，不强制约束基座模型的具体数值。

### 1.2 标准 Transformer 层
```
h' = LayerNorm(h + MultiHeadAttention(h))
h_out = LayerNorm(h' + FFN(h'))
```

其中：
- `MultiHeadAttention(h)`: 标准多头注意力
- `FFN(h) = W_2 · ReLU(W_1 · h + b_1) + b_2`

---

## 2. 抽象层（Abstraction Unit, AU）

### 2.1 统一接口
```
z = Encoder(h_ℓ)           # 编码：提取抽象表示
ĥ_ℓ = Modulator(h_ℓ, z)    # 调制：用抽象表示调整原始表示
```

### 2.2 LoRA-AU 实现

**LoRA 增量（带标准缩放）**：
```
ΔW = (α/r) · B · A
其中：A ∈ ℝ^(d×r), B ∈ ℝ^(r×d), r << d
```

**前向传播**：
```
h_out = W · h + (α/r) · (B · A) · h
```

**初始化**：
- `A ~ N(0, σ²)` （小方差高斯）
- `B = 0` （零初始化，确保初始 ΔW|_{t=0} = 0）
- `α > 0` （如 α=4，标准缩放因子；不能为 0，否则梯度被乘零学不动）
- `B=0` 保证零侵入，`(α/r)` 缩放保证训练早期稳定

**插槽位置（Pythia 目标模块）**：
```python
# 对 Pythia (GPT-NeoX) 架构：
target_modules = [
    "attention.query_key_value",  # Q/K/V 融合投影
    "attention.dense",            # 注意力输出投影
    "mlp.dense_h_to_4h",          # FFN 上投影
    "mlp.dense_4h_to_h"           # FFN 下投影
]
# 在第 3 层和第 6 层应用（layer_idx in [2, 5]）
```

### 2.3 Adapter-AU 实现（备选）

```
z = W_down · h              # d → r (降维)
z' = ReLU(z)
Δh = W_up · z'              # r → d (升维)
h_out = h + α · Δh
```

**初始化**：
- `W_down ~ N(0, σ²)`
- `W_up = 0` （零初始化，确保 Δh|_{t=0} = 0）
- `α > 0` （如 α=1，不能为 0）

**超参数**：
- `r = 4–8` （瓶颈维度）

---

## 3. 同层高速路（Layer-Gated Residual Highway, L-GRH）

### 3.1 核心公式
```
y = x + γ · H(x)
```

其中：
- `x`: 输入（来自该层的某个子模块输出）
- `H(x)`: 高速路模块（可以是加宽的 MLP 或额外的注意力头）
- `γ`: 门控系数（标量或向量）

### 3.2 初始化
```
γ = 0  （初始化为零，确保前向不变：y = x + 0 = x）
```

**梯度特性**：
```
∂y/∂x = 1 + γ · ∂H/∂x
当 γ=0 时：∂y/∂x = 1  （恒等梯度通路）
```

### 3.3 H(x) 的实现选项

**选项 A：加宽 MLP**
```
H(x) = W_2 · ReLU(W_1 · x)
其中 W_1 ∈ ℝ^(d×1.5d), W_2 ∈ ℝ^(1.5d×d)
```

**选项 B：额外注意力头**
```
H(x) = MultiHeadAttention(x, n_heads=2)
```

### 3.4 插槽位置
- 与 AU 同层：第 3 层和第 6 层
- 插入点：在该层 FFN 残差加法之前注入 `y = x + γ·H(x)`，保持与标准残差拓扑一致

---

## 4. 主动注意力（Active Attention）

### 4.1 两相前向

#### Phase 1: Coarse（粗前向）
```
实现约定：
- 仅激活部分注意力头与 FFN 通道（门控/掩码）
- 使用同一套参数，不改变权重形状
- 例如：只计算前 n_heads//2 个头，其余跳过
- **Pythia 上初始不做真实减头**：先以模块开关实现（不开 LoRA/不开 L-GRH）

输出：
- logits_coarse: [batch, seq_len, vocab_size]
- 惊讶度（teacher forcing）：e_i = -log softmax(logits_coarse[i])[gold_token_i]
```

#### Phase 2: Refine（细化）
```
1. 计算 Top-k mask（按样本内选择）：
   M = topk_mask(e, ratio=ρ)
   其中 ρ=0.10 (10% token)

2. 对 M=True 的位置按 token 门控 AU/L-GRH：
   - LoRA-AU：h_out = W·h + M ⊙ ((α/r)·B·A·h)
   - L-GRH：y = x + M ⊙ (γ·H(x))
   - 权重全局共享，增量只在被选 token 生效

3. 重新前向得到：
   logits_refine: [batch, seq_len, vocab_size]

4. 合成最终 logits：
   logits_final = M ⊙ logits_refine + (1-M) ⊙ logits_coarse
```

### 4.2 Top-k 选择策略

**按样本选择（固定比例）**：
```
对每个 batch 样本独立执行：
  M_b = topk(e_b, ratio=ρ)
  其中 ρ = 0.10 (10% token)
```

**带滞回（Hysteresis）**：
```
分位线设定：
  p_high = 1 - ρ          # 例如 0.90
  p_low = 1 - ρ - Δp      # 例如 0.85，其中 Δp = 0.05

threshold_high = quantile(e, p_high)
threshold_low = quantile(e, p_low)

if previously_active:
    M = (e >= threshold_low)   # 更难关闭（保持条件）
else:
    M = (e >= threshold_high)  # 更难开启（进入条件）
```

### 4.3 最小驻留时间
```
if M[i] == True:
    active_steps[i] += 1
    if active_steps[i] < min_dwell:
        M[i] = True  (强制保持开启)

min_dwell = 8–16 steps
```

---

## 5. 验证器增强训练（RSFT）

### 5.1 采样与验证

**两种训练模式**：

**模式 1：有标数据（如 JSON 抽取任务有金标）**
```
for each training sample:
    # 直接用金标训练，无需采样
    loss = cross_entropy(logits_final, gold_labels)
    
    # 可选：若金标不通过验证器，跳过或修复
    if not verifier.check(gold_output):
        continue  # 或尝试修复
```

**模式 2：无标数据（如代码题只有单元测试）**
```
for each training sample:
    candidates = model.sample(k=2, temperature=0.8)
    
    valid_candidates = []
    for candidate in candidates:
        if verifier.check(candidate):
            valid_candidates.append(candidate)
    
    if len(valid_candidates) > 0:
        # 把通过的候选作为监督目标
        loss = cross_entropy(logits_final, accepted_candidate_tokens)
    else:
        # 丢弃该样本，跳过
        continue
```

### 5.2 验证器接口

**任务 A：JSON 抽取**
```python
def verify_json(output: str, schema: dict) -> bool:
    try:
        data = json.loads(output)
        # 1. Schema 验证
        validate(data, schema)
        # 2. 字段一致性（例如：price * quantity = total）
        assert abs(data['price'] * data['quantity'] - data['total']) < 0.01
        return True
    except:
        return False
```

**任务 B：代码题**
```python
def verify_code(code: str, test_cases: list) -> bool:
    try:
        # 在沙箱中执行
        result = pytest.run(code, test_cases, 
                           timeout=5, 
                           memory_limit='256MB',
                           no_network=True)
        return result.passed
    except:
        return False
```

---

## 6. 损失函数

### 6.1 基础损失（MVP-1）
```
L = CrossEntropy(logits_final, labels)
```

其中：
```
logits_final = M ⊙ logits_refine + (1-M) ⊙ logits_coarse
```

**说明**：
- MVP-1 采用固定预算（ρ=0.10），不引入稀疏性惩罚
- L_sparse 留待自适应预算版本使用
- 训练目标对合成后的 logits_final 计算，而非单独的 logits_refine

---

## 7. 训练超参数

### 7.1 优化器
```
optimizer = AdamW8bit(
    lr = 3e-4,
    betas = (0.9, 0.999),
    weight_decay = 0.01,
    eps = 1e-8
)
```

### 7.2 学习率调度
```
warmup_steps = 500
lr_schedule = cosine_with_warmup(
    warmup_steps=500,
    total_steps=10000
)
```

### 7.3 批次与精度
```
batch_size = 1–2  (显存限制)
gradient_accumulation_steps = 16–32
effective_batch_size = 32

precision = FP16 (autocast + GradScaler)
```

### 7.4 梯度裁剪
```
max_grad_norm = 1.0
```

### 7.5 AU/L-GRH 超参数
```
lora_rank = 4–8
lora_alpha = 4 (标准缩放因子，不能为 0)
lora_B_init = 0 (保证零侵入)
gamma_init = 0
gamma_lr = 1e-3 (独立学习率)
```

### 7.6 主动注意力超参数
```
ρ = 0.10  (Top-k 比例：10% token)
Δp = 0.05  (滞回窗口：p_low = 1-ρ-Δp)
min_dwell_steps = 8–16
```

### 7.7 RSFT 超参数
```
k_samples = 2  (无标数据每题采样数)
temperature = 0.8
# 注：有标数据直接用金标，无需采样
```

---

## 8. 评测指标

### 8.1 任务指标
```
- Accuracy / Pass@1
- F1 Score (JSON 抽取)
- 校准误差 ECE (可选)
```

### 8.2 计算指标
```
- FLOPs = sum(层级 FLOPs)
  * Attention: O(seq_len² · d_model · n_heads)
  * FFN: O(seq_len · d_model · d_ff)
  
- 延迟：平均 / P95 / P99
- 显存峰值 (GB)
```

**重要说明（逻辑 FLOPs vs 实测延迟）**：
- MVP-1 统计的是**逻辑 FLOPs**（理论计算量）
- GPU 内核未做稀疏/分桶优化时，Top-k 只带来逻辑 FLOPs 降低
- **延迟未必线性改善**（甚至可能因掩码/分支开销略增）
- **MVP-1 以指标-FLOPs 的 Pareto 为主结论**，不保证立即加速

### 8.3 行为指标
```
- 门控占比 = mean(M) over all steps
- 开关频率 = count(M[t] ≠ M[t-1]) / 100 steps
- AU 激活率 = mean(M > 0)  (M 为 Top-k 掩码)
```

### 8.4 稳定性指标
```
- NaN 计数
- 梯度范数：mean, max, std
- 损失曲线平滑度
```

---

## 9. A/B 对比实验

### 9.1 实验组设置
```
Baseline (A):
  - 固定配置（全头数、全 FFN）
  - 无 AU、无 L-GRH
  
Treatment (B):
  - Coarse → Refine 两相
  - Top-k 开启 AU + L-GRH
```

### 9.2 Uplift 计算
```
uplift = (metric_B - metric_A) / metric_A

统计检验：
- Wilcoxon signed-rank test
- p < 0.05 视为显著
```

---

## 10. Pareto 曲线

### 10.1 扫描参数
```
ρ ∈ {0.05, 0.10, 0.15, 0.20}  (Top-k 比例)
r ∈ {4, 8}  (LoRA 秩)
gamma_scale ∈ {0.5, 1.0, 2.0}
```

### 10.2 曲线绘制
```
x 轴：FLOPs (相对 baseline 的倍数)
y 轴：Accuracy / Pass@1

Pareto 前沿：
  对于每个 FLOPs 值，保留最高 Accuracy 的配置
```

---

## 11. 成功标准（Definition of Done）

### 11.1 功能性
- [ ] 训练循环可运行，无 NaN/Inf
- [ ] 验证器正确过滤样本
- [ ] Top-k 细化逻辑正确触发

### 11.2 性能指标
- [ ] 至少 1 个任务上 uplift > 0 且 p < 0.05
- [ ] Pareto 曲线存在优于 baseline 的点
- [ ] P95 延迟抖动 < 15%

### 11.3 可复现性
- [ ] `reproduce.sh` 一键运行
- [ ] 输出 `results.json` 包含所有指标
- [ ] 生成 Pareto 曲线图（PNG/PDF）

---

## 12. 实现顺序（3 步走）

### Step 1: Baseline
```
实现：
  ✓ 8 层 Transformer
  ✓ 基础训练循环
  ✓ 验证器接口（但不用于训练）
  
验证：
  ✓ 能在 1660 上跑通
  ✓ 输出第一条 baseline 指标
```

### Step 2: AU + L-GRH
```
实现：
  ✓ LoRA-AU（两处插槽，γ=0 初始化）
  ✓ L-GRH（同层，γ=0 初始化）
  
验证：
  ✓ 初始前向与 baseline 完全一致
  ✓ 梯度可正常回传
  ✓ 训练后 γ 和 α 有非零值
```

### Step 3: Top-k + RSFT
```
实现：
  ✓ 两相前向（coarse → refine）
  ✓ Top-k 细化逻辑
  ✓ RSFT 采样与验证
  
验证：
  ✓ 输出 uplift 统计
  ✓ 绘制 Pareto 曲线
  ✓ 完成 PoC v0 报告
```

---

## 附录 A：符号表

| 符号 | 含义 |
|------|------|
| `d` | d_model，隐藏层维度 |
| `r` | LoRA/Adapter 的秩（瓶颈维度，如 4–8）|
| `ρ` (rho) | Top-k 比例（如 ρ=0.10 表示 10%）|
| `M` | Top-k 掩码（布尔或 0/1 张量）|
| `ℓ` | 层索引 |
| `h_ℓ` | 第 ℓ 层的隐藏状态 |
| `z` | 抽象表示（编码后的向量）|
| `γ` | L-GRH 的门控系数 |
| `α` | LoRA/Adapter 的缩放因子 |
| `e` | 惊讶度（负对数似然）|
| `Δp` | 滞回窗口大小（分位线差值）|

---

## 附录 B：关键不等式与约束

### B.1 初始化约束
```
确保初始前向不变：
  ΔW|_{t=0} = (α/r)·B·A|_{t=0} = 0  ⟹  B|_{t=0} = 0
  γ|_{t=0} = 0   ⟹  y|_{t=0} = x
```

### B.2 梯度恒等通路
```
∂L/∂x 包含恒等项：
  ∂y/∂x|_{γ=0} = 1
  
即使高速路未激活，梯度仍可流通
```

### B.3 固定预算约束（MVP-1）
```
mean(M) = ρ  (固定：10%)
通过 Top-k 选择机制保证，无需额外损失项
```

### B.4 数值稳定性
```
梯度裁剪：||∇θ|| ≤ max_grad_norm
FP16 范围：避免 > 65504 或 < 1e-5 的中间值
```

---

**文档版本**：v1.0  
**最后更新**：2025-10-14  
**对应代码版本**：MVP-1

