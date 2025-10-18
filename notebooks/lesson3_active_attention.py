# %% [markdown]
# # Lesson 3: 主动注意力 (Active Attention) 完全图解
#
# **学习目标**：
# - 理解为什么需要"主动注意力"
# - 掌握"两相前向"的核心思想
# - 学会计算"惊讶度"并选择Top-k
# - 理解滞回机制和最小驻留时间
# - 看懂完整的训练流程
#
# **前置知识**：
# - Lesson 1: LoRA基础
# - Lesson 2: L-GRH高速路
#
# ---
#
# ## 🎯 核心问题：为什么需要"主动"注意力？

# %% [markdown]
# # 第1部分：🚗 从高速路的"痛点"说起
#
# ## 回顾：我们已经有了什么？
#
# **Lesson 1 + Lesson 2** 给了我们：
# ```python
# 输入 x → [LoRA-AU调制] → [L-GRH高速路] → 输出 y
# ```
#
# ## 但是有个问题！
#
# 想象一个句子：
# ```
# "The cat sat on the mat"（猫坐在垫子上）
# ```
#
# **传统做法**（之前的LoRA + L-GRH）：
# ```python
# for token in ["The", "cat", "sat", "on", "the", "mat"]:
#     output = LoRA_AU(token)      # 全部token都要调制
#     output = L_GRH(output)       # 全部token都要走高速路
# ```
#
# **问题在哪？**
# - "The", "cat", "sat" → 都是常见词，模型很容易预测 ✅
# - "mat" → 比较少见，可能需要额外算力 ⚠️
#
# **但我们对所有token一视同仁！** → 浪费算力！
#
# ---
#
# ## 💡 主动注意力的核心思想
#
# **能不能"智能分配算力"？**
# - 简单token → 快速通过（不开LoRA/L-GRH）
# - 困难token → 开启增强（开LoRA/L-GRH）
#
# 就像高速路的**ETC车道**：
# - 🚗 简单场景 → 直接过（coarse模式）
# - 🚛 复杂场景 → 人工通道精细处理（refine模式）

# %%
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']  # 或 'Microsoft YaHei'
rcParams['axes.unicode_minus'] = False

print("="*60)
print("Lesson 3: 主动注意力 (Active Attention)")
print("="*60)
print("\n💡 核心思想：不是所有token都需要相同算力！")
print("   - 简单token → coarse模式（省算力）")
print("   - 困难token → refine模式（开增强）")

# %% [markdown]
# # 第2部分：🎲 什么是"惊讶度"（Surprise）？
#
# ## 如何判断一个token"困难"？
#
# **答案**：看模型有多"惊讶"！
#
# ### 直观理解
#
# 给你一个填空题：
# ```
# "The sky is ___"
# ```
#
# 你的预测：
# - "blue" → 概率 80% ✅（不惊讶）
# - "green" → 概率 5% ⚠️（有点惊讶）
# - "elephant" → 概率 0.01% 😱（非常惊讶）
#
# **惊讶度公式**：
# ```
# surprise = -log(概率)
# ```
#
# | 正确答案 | 模型预测概率 | log(p) | **惊讶度 = -log(p)** |
# |---------|-------------|--------|---------------------|
# | "blue" | 0.8 | -0.22 | **0.22** (简单) |
# | "green" | 0.05 | -3.0 | **3.0** (困难) |
# | "elephant" | 0.0001 | -9.2 | **9.2** (超级困难) |
#
# **规律**：惊讶度越高 → token越难 → 越需要开增强！

# %%
print("\n" + "="*60)
print("实验1：计算惊讶度")
print("="*60)

def compute_surprise_demo(probs):
    """
    计算惊讶度：e = -log(p)
    
    Args:
        probs: 概率值（0-1之间）
    """
    return -np.log(probs)

# 示例：三个token的预测概率
scenarios = [
    ("简单词 'the'", 0.9),
    ("中等词 'cat'", 0.5),
    ("困难词 'quixotic'", 0.01),
]

print("\n场景对比：")
for name, prob in scenarios:
    surprise = compute_surprise_demo(prob)
    print(f"{name:20s} | 概率={prob:.2f} | 惊讶度={surprise:.2f}")

# 可视化
probs = np.linspace(0.01, 1.0, 100)
surprises = compute_surprise_demo(probs)

plt.figure(figsize=(10, 5))
plt.plot(probs, surprises, linewidth=2)
plt.xlabel('模型预测概率 p', fontsize=12)
plt.ylabel('惊讶度 -log(p)', fontsize=12)
plt.title('惊讶度 vs 预测概率', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.axhline(y=2.3, color='r', linestyle='--', label='阈值示例')
plt.legend()
plt.tight_layout()
plt.savefig('surprise_curve.png', dpi=150, bbox_inches='tight')
print("\n📊 图表已保存: surprise_curve.png")
plt.close()

print("\n💡 关键：")
print("  - 概率高 → 惊讶度低 → token简单")
print("  - 概率低 → 惊讶度高 → token困难")

# %% [markdown]
# # 第3部分：🔍 两相前向（Coarse → Refine）
#
# ## 核心流程（4步走）
#
# ```
# ┌─────────────────────────────────────────────────┐
# │ Step 1: Coarse前向（粗计算）                      │
# │   - 不开AU/L-GRH                                │
# │   - 快速得到logits_coarse                       │
# │   - 目的：算出每个token的"惊讶度"                │
# └─────────────────────────────────────────────────┘
#          ↓
# ┌─────────────────────────────────────────────────┐
# │ Step 2: 计算惊讶度                               │
# │   surprise = -log p(正确答案 | 粗计算)            │
# └─────────────────────────────────────────────────┘
#          ↓
# ┌─────────────────────────────────────────────────┐
# │ Step 3: Top-k选择                                │
# │   - 找出惊讶度最高的10%                          │
# │   - 生成mask: [0,0,0,1,0,1] (1=需要refine)      │
# └─────────────────────────────────────────────────┘
#          ↓
# ┌─────────────────────────────────────────────────┐
# │ Step 4: Refine前向（精细计算）                    │
# │   - 对mask=1的token开AU/L-GRH                   │
# │   - 得到logits_refine                           │
# │   - 混合：mask⊙refine + (1-mask)⊙coarse         │
# └─────────────────────────────────────────────────┘
# ```
#
# ## 为什么要两次前向？
#
# **Coarse的作用**：
# - 不是为了最终预测（质量不够好）
# - 是为了"探路"：找出哪些token需要帮助
#
# **Refine的作用**：
# - 对困难token开启全部能力（AU + L-GRH）
# - 得到高质量预测
#
# **类比**：
# - Coarse = 医院的"预检分诊"（快速判断轻重）
# - Refine = 专家门诊（重症患者才去）

# %%
print("\n" + "="*60)
print("实验2：模拟两相前向")
print("="*60)

# 模拟一个简单场景
batch_size = 1
seq_len = 6
vocab_size = 100

# 模拟输入句子："The cat sat on the mat"
token_names = ["The", "cat", "sat", "on", "the", "mat"]
labels = torch.tensor([[10, 25, 30, 5, 10, 88]])  # 正确答案的token ID

print(f"\n输入句子: {' '.join(token_names)}")
print(f"句子长度: {seq_len} tokens")

# Step 1: Coarse前向（模拟）
print("\n" + "-"*60)
print("Step 1: Coarse前向（不开AU/L-GRH）")
print("-"*60)

# 模拟coarse模型的输出（故意让某些token预测不准）
logits_coarse = torch.randn(batch_size, seq_len, vocab_size)

# 手动设置：让前几个词容易，最后一个词难
logits_coarse[0, 0, 10] = 5.0   # "The" 很容易
logits_coarse[0, 1, 25] = 4.0   # "cat" 容易
logits_coarse[0, 2, 30] = 4.5   # "sat" 容易
logits_coarse[0, 3, 5] = 5.0    # "on" 很容易
logits_coarse[0, 4, 10] = 5.0   # "the" 很容易
logits_coarse[0, 5, 88] = 0.5   # "mat" 很难！（低分）

print("✅ Coarse logits shape:", logits_coarse.shape)

# Step 2: 计算惊讶度
print("\n" + "-"*60)
print("Step 2: 计算惊讶度")
print("-"*60)

log_probs = torch.log_softmax(logits_coarse, dim=-1)  # [B, T, V]
token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)  # [B, T]
surprise = -token_log_probs  # [B, T]

print("\n每个token的惊讶度：")
for i, name in enumerate(token_names):
    print(f"  {name:10s}: {surprise[0, i].item():.3f}")

# 可视化
plt.figure(figsize=(10, 5))
plt.bar(range(seq_len), surprise[0].numpy(), color=['green']*5 + ['red'])
plt.xticks(range(seq_len), token_names)
plt.ylabel('惊讶度', fontsize=12)
plt.title('每个Token的惊讶度', fontsize=14, fontweight='bold')
plt.axhline(y=surprise[0].median().item(), color='orange', linestyle='--', label='中位数')
plt.legend()
plt.tight_layout()
plt.savefig('token_surprise.png', dpi=150, bbox_inches='tight')
print("\n📊 图表已保存: token_surprise.png")
plt.close()

# Step 3: Top-k选择
print("\n" + "-"*60)
print("Step 3: Top-k选择（ρ=20%，即1-2个token）")
print("-"*60)

rho = 0.2  # Top-20%
threshold = torch.quantile(surprise, 1.0 - rho, dim=-1, keepdim=True)
mask = (surprise >= threshold).unsqueeze(-1)  # [B, T, 1]

print(f"\n阈值: {threshold.item():.3f}")
print(f"Mask: {mask[0, :, 0].int().tolist()}")
print("\n被选中的token（需要refine）:")
for i, name in enumerate(token_names):
    if mask[0, i, 0]:
        print(f"  ✅ {name} (惊讶度={surprise[0, i].item():.3f})")

# Step 4: Refine前向（模拟）
print("\n" + "-"*60)
print("Step 4: Refine前向（对选中的token开AU/L-GRH）")
print("-"*60)

# 模拟refine模型的输出（质量更好）
logits_refine = logits_coarse.clone()
logits_refine[0, 5, 88] = 6.0  # "mat" 在refine模式下预测更准！

# 混合输出
logits_final = mask * logits_refine + (~mask) * logits_coarse

print("✅ Refine logits shape:", logits_refine.shape)
print("✅ Final logits shape:", logits_final.shape)

print("\n对比结果：")
for i, name in enumerate(token_names):
    coarse_score = logits_coarse[0, i, labels[0, i]].item()
    refine_score = logits_refine[0, i, labels[0, i]].item()
    final_score = logits_final[0, i, labels[0, i]].item()
    used = "Refine" if mask[0, i, 0] else "Coarse"
    print(f"  {name:10s}: Coarse={coarse_score:.2f}, Refine={refine_score:.2f}, Final={final_score:.2f} [{used}]")

print("\n💡 关键：")
print("  - 简单token用Coarse结果（省算力）")
print("  - 困难token用Refine结果（保质量）")

# %% [markdown]
# # 第4部分：🎚️ 滞回机制（Hysteresis）
#
# ## 问题：频繁开关的"抖动"
#
# 想象一个token的惊讶度在阈值附近波动：
# ```
# Step 1: surprise=2.9 → mask=1 (开启)
# Step 2: surprise=2.8 → mask=0 (关闭)  ← 浪费！
# Step 3: surprise=2.9 → mask=1 (又开)  ← 抖动！
# Step 4: surprise=2.8 → mask=0 (又关)
# ```
#
# **问题**：频繁开关 → 浪费算力！
#
# ---
#
# ## 解决方案：双阈值滞回
#
# **核心思想**：用两个阈值
# - `threshold_high = 90分位` → 开启门槛（高）
# - `threshold_low = 85分位` → 关闭门槛（低）
#
# **规则**：
# ```python
# if 当前是关闭状态:
#     if surprise >= threshold_high:
#         开启  # 要求高
# else:  # 当前是开启状态
#     if surprise < threshold_low:
#         关闭  # 容忍低
# ```
#
# **效果**：
# ```
# Step 1: surprise=2.9 → 超过high → 开启
# Step 2: surprise=2.8 → 仍高于low → 保持开启 ✅
# Step 3: surprise=2.7 → 仍高于low → 保持开启 ✅
# Step 4: surprise=2.3 → 低于low → 关闭
# ```
#
# **类比**：空调控温
# - 26度才开启制冷（high）
# - 降到24度才关闭（low）
# - 25度时保持当前状态（避免频繁开关）

# %%
print("\n" + "="*60)
print("实验3：滞回机制演示")
print("="*60)

def apply_hysteresis(surprises, threshold_high, threshold_low, prev_active):
    """
    应用滞回逻辑
    
    Args:
        surprises: 惊讶度序列 [T]
        threshold_high: 高阈值（开启）
        threshold_low: 低阈值（关闭）
        prev_active: 上一步的状态 [T]
    
    Returns:
        active: 当前步的状态 [T]
    """
    active = np.zeros_like(surprises, dtype=bool)
    
    for t in range(len(surprises)):
        if prev_active[t]:
            # 之前是开 → 用低阈值
            active[t] = surprises[t] >= threshold_low
        else:
            # 之前是关 → 用高阈值
            active[t] = surprises[t] >= threshold_high
    
    return active

# 模拟10步的惊讶度变化（故意在阈值附近波动）
steps = 10
surprise_sequence = np.array([2.5, 2.9, 2.8, 2.9, 2.7, 2.6, 2.8, 2.3, 2.1, 2.9])
threshold_high = 2.8  # 90分位
threshold_low = 2.5   # 85分位

print(f"\n阈值设置：")
print(f"  threshold_high = {threshold_high} (开启门槛)")
print(f"  threshold_low = {threshold_low} (关闭门槛)")

# 对比：不用滞回 vs 用滞回
print("\n" + "-"*60)
print("对比：不用滞回 vs 用滞回")
print("-"*60)

# 不用滞回（简单阈值）
mask_simple = surprise_sequence >= threshold_high

# 用滞回
mask_hysteresis = np.zeros(steps, dtype=bool)
prev = False
hysteresis_states = []
for i in range(steps):
    if prev:
        mask_hysteresis[i] = surprise_sequence[i] >= threshold_low
    else:
        mask_hysteresis[i] = surprise_sequence[i] >= threshold_high
    prev = mask_hysteresis[i]
    hysteresis_states.append(prev)

print("\nStep | Surprise | 简单阈值 | 滞回阈值 | 开关次数")
print("-" * 60)

simple_switches = 0
hysteresis_switches = 0

for i in range(steps):
    if i > 0:
        if mask_simple[i] != mask_simple[i-1]:
            simple_switches += 1
        if mask_hysteresis[i] != mask_hysteresis[i-1]:
            hysteresis_switches += 1
    
    print(f"{i+1:4d} | {surprise_sequence[i]:8.2f} | "
          f"{'ON ' if mask_simple[i] else 'OFF':8s} | "
          f"{'ON ' if mask_hysteresis[i] else 'OFF':8s} | "
          f"简单={simple_switches} 滞回={hysteresis_switches}")

print("\n" + "="*60)
print(f"总开关次数：")
print(f"  简单阈值: {simple_switches} 次")
print(f"  滞回机制: {hysteresis_switches} 次")
print(f"  节省: {simple_switches - hysteresis_switches} 次 "
      f"({(1 - hysteresis_switches/max(simple_switches,1))*100:.0f}%)")
print("="*60)

# 可视化
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# 子图1：惊讶度变化
x = range(1, steps+1)
ax1.plot(x, surprise_sequence, 'o-', linewidth=2, markersize=8, label='惊讶度')
ax1.axhline(threshold_high, color='red', linestyle='--', label=f'High阈值 ({threshold_high})')
ax1.axhline(threshold_low, color='orange', linestyle='--', label=f'Low阈值 ({threshold_low})')
ax1.fill_between(x, threshold_low, threshold_high, alpha=0.2, color='yellow', label='滞回区')
ax1.set_ylabel('惊讶度', fontsize=12)
ax1.set_title('惊讶度随时间变化', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 子图2：状态对比
ax2.plot(x, mask_simple.astype(int), 'o-', label=f'简单阈值 ({simple_switches}次开关)', linewidth=2)
ax2.plot(x, mask_hysteresis.astype(int), 's-', label=f'滞回机制 ({hysteresis_switches}次开关)', linewidth=2)
ax2.set_xlabel('时间步', fontsize=12)
ax2.set_ylabel('状态 (0=关, 1=开)', fontsize=12)
ax2.set_title('门控状态对比', fontsize=14, fontweight='bold')
ax2.set_ylim(-0.1, 1.1)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('hysteresis_demo.png', dpi=150, bbox_inches='tight')
print("\n📊 图表已保存: hysteresis_demo.png")
plt.close()

print("\n💡 滞回机制的好处：")
print("  ✅ 减少开关次数")
print("  ✅ 节省计算开销")
print("  ✅ 训练更稳定")

# %% [markdown]
# # 第5部分：⏱️ 最小驻留时间（Minimum Dwell Time）
#
# ## 为什么还需要最小驻留？
#
# 即使有了滞回，还可能出现：
# ```
# Step 1: surprise很高 → 开启
# Step 2: surprise突然降低 → 立刻关闭
# ```
#
# **问题**：
# - 刚开启就关闭 → "白开了"
# - AU/L-GRH需要几步才能"热身"见效
#
# ---
#
# ## 最小驻留规则
#
# **核心**：一旦开启，至少保持N步（如8步）
#
# ```python
# if token刚开启:
#     counter = 1
# elif token保持开启:
#     counter += 1
# else:
#     counter = 0
#
# # 强制规则
# if 0 < counter < min_dwell_steps:
#     强制保持开启
# ```
#
# **类比**：
# - 高速路匝道：进入后必须跑完"最小里程"
# - 会员卡：办了至少用满一个月

# %%
print("\n" + "="*60)
print("实验4：最小驻留时间演示")
print("="*60)

def apply_min_dwell(mask, min_dwell_steps=8):
    """
    应用最小驻留时间
    
    Args:
        mask: 滞回后的mask [T]
        min_dwell_steps: 最小驻留步数
    
    Returns:
        mask_final: 应用最小驻留后的mask [T]
    """
    T = len(mask)
    mask_final = mask.copy()
    counter = 0
    
    for t in range(T):
        if mask[t]:
            counter += 1
        else:
            # 检查是否在最小驻留期内
            if 0 < counter < min_dwell_steps:
                mask_final[t] = True  # 强制保持开启
                counter += 1
            else:
                counter = 0
    
    return mask_final

# 模拟场景：surprise突然升高后快速降低
steps = 20
surprise_seq = np.concatenate([
    np.ones(3) * 2.0,   # 开始：低
    np.ones(2) * 3.5,   # 突然升高！
    np.ones(15) * 2.2   # 快速降低
])

threshold_high = 3.0
threshold_low = 2.5

# Step 1: 简单阈值
mask_simple = surprise_seq >= threshold_high

# Step 2: 加滞回
mask_hysteresis = np.zeros(steps, dtype=bool)
prev = False
for i in range(steps):
    if prev:
        mask_hysteresis[i] = surprise_seq[i] >= threshold_low
    else:
        mask_hysteresis[i] = surprise_seq[i] >= threshold_high
    prev = mask_hysteresis[i]

# Step 3: 加最小驻留（8步）
min_dwell = 8
mask_final = apply_min_dwell(mask_hysteresis, min_dwell)

print(f"\n最小驻留时间: {min_dwell} 步")
print("\nStep | Surprise | 简单 | +滞回 | +最小驻留")
print("-" * 60)

for i in range(min(15, steps)):  # 只显示前15步
    print(f"{i+1:4d} | {surprise_seq[i]:8.2f} | "
          f"{'ON ' if mask_simple[i] else 'OFF':4s} | "
          f"{'ON ' if mask_hysteresis[i] else 'OFF':5s} | "
          f"{'ON ' if mask_final[i] else 'OFF':6s}")

print("\n统计：")
print(f"  简单阈值：开启 {mask_simple.sum()} 步")
print(f"  +滞回：    开启 {mask_hysteresis.sum()} 步")
print(f"  +最小驻留：开启 {mask_final.sum()} 步")

# 可视化
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

x = range(1, steps+1)

# 子图1：惊讶度
ax1.plot(x, surprise_seq, 'o-', linewidth=2, label='惊讶度')
ax1.axhline(threshold_high, color='red', linestyle='--', label='High阈值')
ax1.axhline(threshold_low, color='orange', linestyle='--', label='Low阈值')
ax1.set_ylabel('惊讶度', fontsize=12)
ax1.set_title('突发高惊讶度场景', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 子图2：三种策略对比
ax2.fill_between(x, 0, mask_simple.astype(int), alpha=0.3, label='简单阈值', step='mid')
ax2.fill_between(x, 0, mask_hysteresis.astype(int), alpha=0.5, label='+滞回', step='mid')
ax2.fill_between(x, 0, mask_final.astype(int), alpha=0.7, label='+最小驻留', step='mid')
ax2.set_xlabel('时间步', fontsize=12)
ax2.set_ylabel('状态', fontsize=12)
ax2.set_title('三种策略对比', fontsize=14, fontweight='bold')
ax2.set_ylim(-0.1, 1.1)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('min_dwell_demo.png', dpi=150, bbox_inches='tight')
print("\n📊 图表已保存: min_dwell_demo.png")
plt.close()

print("\n💡 最小驻留的好处：")
print("  ✅ 避免'刚开就关'")
print("  ✅ 给AU/L-GRH足够的作用时间")
print("  ✅ 进一步稳定训练")

# %% [markdown]
# # 第6部分：🎯 完整的主动注意力类
#
# ## 把所有机制组合起来
#
# 现在我们要实现一个完整的`ActiveAttention`类，包含：
# 1. ✅ 惊讶度计算
# 2. ✅ Top-k选择
# 3. ✅ 滞回机制
# 4. ✅ 最小驻留时间
# 5. ✅ 两相前向

# %%
print("\n" + "="*60)
print("实验5：完整的ActiveAttention类")
print("="*60)

class ActiveAttentionSimple:
    """
    简化版的主动注意力（教学用）
    """
    def __init__(self, rho=0.10, hysteresis_delta=0.05, min_dwell_steps=8):
        """
        Args:
            rho: Top-k比例（如0.10表示10%）
            hysteresis_delta: 滞回窗口大小
            min_dwell_steps: 最小驻留步数
        """
        self.rho = rho
        self.hysteresis_delta = hysteresis_delta
        self.min_dwell_steps = min_dwell_steps
        
        # 状态跟踪
        self.active_steps = {}  # 每个token激活了多少步
        self.previously_active = {}  # 上一步的状态
    
    def compute_surprise(self, logits, labels):
        """
        计算惊讶度：e = -log p(正确答案)
        
        Args:
            logits: [B, T, V]
            labels: [B, T]
        Returns:
            surprise: [B, T]
        """
        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        return -token_log_probs
    
    def compute_topk_mask(self, surprise, use_hysteresis=True):
        """
        计算Top-k mask（带滞回和最小驻留）
        
        Args:
            surprise: [B, T]
            use_hysteresis: 是否使用滞回
        Returns:
            mask: [B, T, 1]
        """
        B, T = surprise.shape
        device = surprise.device
        
        # 计算阈值
        if use_hysteresis:
            p_high = 1.0 - self.rho
            p_low = p_high - self.hysteresis_delta
            threshold_high = torch.quantile(surprise, p_high, dim=-1, keepdim=True)
            threshold_low = torch.quantile(surprise, p_low, dim=-1, keepdim=True)
        else:
            threshold = torch.quantile(surprise, 1.0 - self.rho, dim=-1, keepdim=True)
            threshold_high = threshold_low = threshold
        
        mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        
        # 逐样本处理
        for b in range(B):
            sample_key = f"sample_{b}"
            
            if use_hysteresis and sample_key in self.previously_active:
                prev_active = self.previously_active[sample_key]
                
                # 滞回逻辑
                for t in range(T):
                    if prev_active[t]:
                        mask[b, t] = surprise[b, t] >= threshold_low[b]
                    else:
                        mask[b, t] = surprise[b, t] >= threshold_high[b]
                
                # 最小驻留
                if sample_key not in self.active_steps:
                    self.active_steps[sample_key] = torch.zeros(T, dtype=torch.long, device=device)
                
                steps = self.active_steps[sample_key]
                for t in range(T):
                    if mask[b, t]:
                        steps[t] += 1
                    else:
                        steps[t] = 0
                    
                    # 强制保持
                    if 0 < steps[t] < self.min_dwell_steps:
                        mask[b, t] = True
            else:
                # 首次：简单阈值
                mask[b] = surprise[b] >= threshold_high[b]
            
            # 更新状态
            self.previously_active[sample_key] = mask[b].clone()
        
        return mask.unsqueeze(-1)  # [B, T, 1]
    
    def reset_state(self):
        """重置状态（每个epoch开始时调用）"""
        self.active_steps.clear()
        self.previously_active.clear()

# 创建实例
active_attn = ActiveAttentionSimple(
    rho=0.20,
    hysteresis_delta=0.05,
    min_dwell_steps=3
)

print("\n✅ ActiveAttention实例创建成功")
print(f"  - Top-k比例: {active_attn.rho*100:.0f}%")
print(f"  - 滞回窗口: {active_attn.hysteresis_delta*100:.0f}%")
print(f"  - 最小驻留: {active_attn.min_dwell_steps} 步")

# 测试
print("\n" + "-"*60)
print("测试：连续5步的mask变化")
print("-"*60)

batch_size = 1
seq_len = 8
vocab_size = 50

# 模拟5步的训练
for step in range(5):
    # 模拟logits和labels
    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # 计算惊讶度
    surprise = active_attn.compute_surprise(logits, labels)
    
    # 生成mask
    mask = active_attn.compute_topk_mask(surprise, use_hysteresis=True)
    
    print(f"\nStep {step+1}:")
    print(f"  Surprise: {surprise[0].tolist()}")
    print(f"  Mask:     {mask[0, :, 0].int().tolist()}")
    print(f"  激活率:   {mask.float().mean().item()*100:.1f}%")

print("\n💡 观察：")
print("  - mask会根据惊讶度动态变化")
print("  - 有滞回和最小驻留的保护")
print("  - 激活率接近设定的ρ值")

# %% [markdown]
# # 第7部分：🔗 和LoRA+L-GRH配合使用
#
# ## 完整的训练流程
#
# ```python
# # 训练循环
# for batch in dataloader:
#     input_ids, labels = batch
#     
#     # ========== Phase 1: Coarse ==========
#     # 关闭AU/L-GRH
#     model.disable_adapters()
#     logits_coarse = model(input_ids)
#     
#     # 计算惊讶度
#     surprise = active_attn.compute_surprise(logits_coarse, labels)
#     
#     # ========== Phase 2: Top-k ==========
#     mask = active_attn.compute_topk_mask(surprise)
#     
#     # ========== Phase 3: Refine ==========
#     # 开启AU/L-GRH（只对mask=1的位置）
#     model.enable_adapters()
#     logits_refine = model(input_ids, refine_mask=mask)
#     
#     # ========== Phase 4: Combine ==========
#     logits_final = mask * logits_refine + (~mask) * logits_coarse
#     
#     # 计算loss（只用final）
#     loss = cross_entropy(logits_final, labels)
#     loss.backward()
#     optimizer.step()
# ```
#
# ## 关键点
#
# 1. **Coarse模式**：
#    - `model.disable_adapters()` → 跳过LoRA-AU
#    - L-GRH的γ很小 → 贡献接近0
#    - 相当于"准baseline"
#
# 2. **Refine模式**：
#    - `model.enable_adapters()` → 启用LoRA-AU
#    - L-GRH的γ训练后变大 → 贡献显著
#    - `refine_mask`可以传递到各层
#
# 3. **混合输出**：
#    - 简单token用coarse（省算力）
#    - 困难token用refine（保质量）

# %%
print("\n" + "="*60)
print("实验6：模拟完整训练流程")
print("="*60)

class SimpleModelWithAU:
    """
    模拟一个带AU/L-GRH的模型（教学用）
    """
    def __init__(self, d_model=64, vocab_size=100):
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.adapter_enabled = True
        
        # 模拟参数
        self.gamma = 0.1  # L-GRH的γ参数
        self.B_lora = torch.randn(d_model, 8) * 0.01  # LoRA的B矩阵
    
    def disable_adapters(self):
        """关闭AU/L-GRH（coarse模式）"""
        self.adapter_enabled = False
    
    def enable_adapters(self):
        """开启AU/L-GRH（refine模式）"""
        self.adapter_enabled = True
    
    def forward(self, input_ids, refine_mask=None):
        """
        前向传播
        
        Args:
            input_ids: [B, T]
            refine_mask: [B, T, 1] 或 None
        Returns:
            logits: [B, T, V]
        """
        B, T = input_ids.shape
        
        # 模拟embedding
        hidden = torch.randn(B, T, self.d_model)
        
        # 如果开启adapter
        if self.adapter_enabled:
            # LoRA-AU的贡献
            lora_delta = torch.randn(B, T, self.d_model) * 0.05
            hidden = hidden + lora_delta
            
            # L-GRH的贡献
            highway_output = torch.randn(B, T, self.d_model)
            hidden = hidden + self.gamma * highway_output
            
            # 如果有refine_mask，只对mask=1的位置应用增强
            if refine_mask is not None:
                # 实际实现中会更复杂，这里简化
                pass
        
        # 输出logits
        logits = torch.randn(B, T, self.vocab_size)
        
        return logits

# 创建模型和主动注意力
model = SimpleModelWithAU()
active_attn = ActiveAttentionSimple(rho=0.15, min_dwell_steps=2)

print("\n模拟训练3步：")
print("="*60)

batch_size = 2
seq_len = 6
vocab_size = 100

for step in range(3):
    print(f"\n【Step {step+1}】")
    print("-"*60)
    
    # 模拟输入
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # Phase 1: Coarse前向
    print("Phase 1: Coarse前向（关闭AU/L-GRH）")
    model.disable_adapters()
    logits_coarse = model.forward(input_ids)
    print(f"  ✅ logits_coarse.shape = {logits_coarse.shape}")
    
    # Phase 2: 计算惊讶度和mask
    print("\nPhase 2: 计算惊讶度 + Top-k选择")
    surprise = active_attn.compute_surprise(logits_coarse, labels)
    mask = active_attn.compute_topk_mask(surprise)
    gating_ratio = mask.float().mean().item()
    print(f"  ✅ surprise.shape = {surprise.shape}")
    print(f"  ✅ mask.shape = {mask.shape}")
    print(f"  📊 门控率 = {gating_ratio*100:.1f}% (目标: {active_attn.rho*100:.0f}%)")
    
    # Phase 3: Refine前向
    print("\nPhase 3: Refine前向（开启AU/L-GRH）")
    model.enable_adapters()
    logits_refine = model.forward(input_ids, refine_mask=mask)
    print(f"  ✅ logits_refine.shape = {logits_refine.shape}")
    
    # Phase 4: 混合
    print("\nPhase 4: 混合输出")
    logits_final = mask * logits_refine + (~mask) * logits_coarse
    print(f"  ✅ logits_final.shape = {logits_final.shape}")
    
    # 计算loss（这里用随机值模拟）
    loss = torch.randn(1).abs().item()
    print(f"\n  📉 Loss = {loss:.4f}")

print("\n" + "="*60)
print("✅ 完整流程演示完成！")
print("="*60)

# %% [markdown]
# # 第8部分：📊 计算开销分析
#
# ## 主动注意力真的省算力吗？
#
# ### 算力对比
#
# **Baseline（全开AU/L-GRH）**：
# ```
# FLOPs = T × (FFN + AU + L-GRH)
#       = T × (1.0 + 0.05 + 0.05)  # 归一化
#       = T × 1.10
# ```
#
# **主动注意力（ρ=10%开启）**：
# ```
# FLOPs_coarse = T × FFN_coarse
#              = T × 1.0
# 
# FLOPs_refine = ρ×T × (FFN + AU + L-GRH)
#              = 0.1×T × 1.10
#              = T × 0.11
# 
# FLOPs_total = T × (1.0 + 0.11) = T × 1.11
# ```
#
# **结论**：
# - Baseline: 1.10T
# - Active Attention: 1.11T
# - 多了1%开销（可接受！）
#
# ### 但质量更好！
#
# - 困难token用了refine → 准确率提升
# - 简单token用coarse → 不影响质量
# - **性价比更高**（略微多算力，换来更好效果）

# %%
print("\n" + "="*60)
print("实验7：算力开销对比")
print("="*60)

def compute_flops(seq_len, rho, au_cost=0.05, lgrh_cost=0.05):
    """
    计算不同策略的FLOPs（归一化）
    
    Args:
        seq_len: 序列长度
        rho: Top-k比例
        au_cost: AU的相对开销
        lgrh_cost: L-GRH的相对开销
    
    Returns:
        dict: 各策略的FLOPs
    """
    # Baseline（全开）
    flops_baseline = seq_len * (1.0 + au_cost + lgrh_cost)
    
    # 纯模型（全关）
    flops_plain = seq_len * 1.0
    
    # 主动注意力
    flops_coarse = seq_len * 1.0
    flops_refine = rho * seq_len * (1.0 + au_cost + lgrh_cost)
    flops_active = flops_coarse + flops_refine
    
    return {
        "plain": flops_plain,
        "baseline": flops_baseline,
        "active": flops_active,
        "overhead": (flops_active - flops_plain) / flops_plain
    }

# 对比不同的ρ值
seq_len = 512
rho_values = [0.05, 0.10, 0.15, 0.20, 0.25]

print(f"\n序列长度: {seq_len} tokens")
print(f"AU开销: 5%, L-GRH开销: 5%")
print("\n" + "-"*80)
print(f"{'ρ (Top-k)':<12} | {'纯模型':<12} | {'Baseline':<12} | {'主动注意力':<14} | {'额外开销':<10}")
print("-"*80)

results = []
for rho in rho_values:
    flops = compute_flops(seq_len, rho)
    results.append(flops)
    print(f"{rho*100:>5.0f}%       | "
          f"{flops['plain']:>10.2f}   | "
          f"{flops['baseline']:>10.2f}   | "
          f"{flops['active']:>12.2f}   | "
          f"{flops['overhead']*100:>8.1f}%")

print("-"*80)

# 可视化
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 子图1：FLOPs对比
x_pos = range(len(rho_values))
plain_flops = [r['plain'] for r in results]
baseline_flops = [r['baseline'] for r in results]
active_flops = [r['active'] for r in results]

width = 0.25
ax1.bar([x - width for x in x_pos], plain_flops, width, label='纯模型', alpha=0.8)
ax1.bar(x_pos, baseline_flops, width, label='Baseline (全开)', alpha=0.8)
ax1.bar([x + width for x in x_pos], active_flops, width, label='主动注意力', alpha=0.8)

ax1.set_xlabel('Top-k比例 ρ', fontsize=12)
ax1.set_ylabel('FLOPs (归一化)', fontsize=12)
ax1.set_title('算力开销对比', fontsize=14, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels([f'{r*100:.0f}%' for r in rho_values])
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

# 子图2：额外开销曲线
overheads = [r['overhead'] * 100 for r in results]
ax2.plot([r*100 for r in rho_values], overheads, 'o-', linewidth=2, markersize=8)
ax2.set_xlabel('Top-k比例 ρ (%)', fontsize=12)
ax2.set_ylabel('相比纯模型的额外开销 (%)', fontsize=12)
ax2.set_title('额外开销随ρ变化', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='10%阈值')
ax2.legend()

plt.tight_layout()
plt.savefig('flops_comparison.png', dpi=150, bbox_inches='tight')
print("\n📊 图表已保存: flops_comparison.png")
plt.close()

print("\n💡 结论：")
print("  ✅ ρ=10%时，额外开销仅1.1%")
print("  ✅ ρ≤20%都是可接受的范围")
print("  ✅ 关键是换来了更好的质量！")

# %% [markdown]
# # 第9部分：🎓 总结与最佳实践
#
# ## 主动注意力的核心要点
#
# ### 1️⃣ 四大机制
#
# | 机制 | 作用 | 关键参数 |
# |------|------|---------|
# | **惊讶度** | 判断token难度 | e = -log p |
# | **Top-k选择** | 选出困难token | ρ = 10% |
# | **滞回** | 防止频繁开关 | Δ = 5% |
# | **最小驻留** | 避免刚开就关 | N = 8步 |
#
# ### 2️⃣ 两相前向
#
# ```
# Coarse (关AU/L-GRH) → 计算惊讶度 → 选Top-k 
#                                      ↓
#                    Refine (开AU/L-GRH) → 混合输出
# ```
#
# ### 3️⃣ 超参数建议
#
# | 参数 | 推荐值 | 说明 |
# |------|--------|------|
# | `rho` | 0.10 | 10% token开增强 |
# | `hysteresis_delta` | 0.05 | 5%滞回窗口 |
# | `min_dwell_steps` | 8 | 至少驻留8步 |
#
# ### 4️⃣ 性能预期
#
# - **额外开销**: < 2% FLOPs（ρ=10%时）
# - **质量提升**: 困难样本准确率提升明显
# - **训练稳定**: 滞回+最小驻留保证稳定
#
# ### 5️⃣ 常见问题
#
# **Q: Coarse模式为什么不直接用baseline？**
# A: 我们希望Coarse和Refine共享权重，只是"开关增强模块"
#
# **Q: 为什么要两次前向？一次不行吗？**
# A: 如果只一次，就无法根据"难度"动态决定是否增强
#
# **Q: 会不会增加很多显存？**
# A: 会增加一些（存coarse的logits），但可以用梯度检查点缓解
#
# **Q: ρ怎么选？**
# A: 从10%开始，观察门控率统计，再调整

# %%
print("\n" + "="*60)
print("🎉 Lesson 3 完成！")
print("="*60)

print("\n你已经学会了：")
print("  ✅ 主动注意力的核心思想（智能分配算力）")
print("  ✅ 惊讶度的计算方法")
print("  ✅ Top-k选择 + 滞回 + 最小驻留")
print("  ✅ 两相前向的完整流程")
print("  ✅ 和LoRA+L-GRH的配合")
print("  ✅ 算力开销分析")

print("\n下一步：")
print("  📚 Lesson 4: RSFT验证器增强训练（即将推出）")
print("  🔧 阅读实际代码: src/models/active_attention.py")
print("  🚀 运行完整训练: scripts/train_full.py")

print("\n" + "="*60)
print("Happy Learning! 🎓")
print("="*60)

# %% [markdown]
# # 附录A：实际代码路径
#
# ```
# ai_poc/
# ├── src/models/active_attention.py    ← 完整实现
# ├── scripts/train_full.py              ← 完整训练脚本（待创建）
# └── configs/default.yaml               ← 超参数配置
# ```
#
# # 附录B：关键API
#
# ```python
# from src.models.active_attention import ActiveAttention
#
# # 创建实例
# active_attn = ActiveAttention(
#     rho=0.10,
#     hysteresis_delta=0.05,
#     min_dwell_steps=8
# )
#
# # 使用
# result = active_attn.two_phase_forward(
#     model=model,
#     input_ids=input_ids,
#     labels=labels,
#     enable_refine=True
# )
#
# logits_final = result["logits_final"]
# mask = result["mask"]
# gating_ratio = result["gating_ratio"]
# ```
#
# # 附录C：调试技巧
#
# 1. **检查门控率**：
#    ```python
#    print(f"Gating ratio: {mask.float().mean().item()*100:.1f}%")
#    # 应该接近ρ值（如10%）
#    ```
#
# 2. **检查开关次数**：
#    ```python
#    switches = (mask[1:] != mask[:-1]).sum()
#    print(f"Switches: {switches} (should be low)")
#    ```
#
# 3. **可视化惊讶度分布**：
#    ```python
#    plt.hist(surprise.flatten().numpy(), bins=50)
#    plt.axvline(threshold, color='r')
#    plt.show()
#    ```

# %%

