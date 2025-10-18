# %% [markdown]
# # 第1课：LoRA 核心概念 - 从零理解
#
# **目标**：用最简单的例子理解 LoRA 到底是什么  
# **时间**：15-20 分钟
#
# ## 使用方法
# 1. 在 VSCode 中打开这个文件
# 2. 点击代码块左边的 "Run Cell" 按钮
# 3. 或按 Shift+Enter 逐个运行
#
# ## 预备知识
# - 矩阵乘法（高中数学）
# - Python 基础

# %% [markdown]
# # 第1部分：问题 - 为什么需要 LoRA？
#
# ## 传统方式训练大模型的问题
#
# ```
# 大模型（如 GPT）有 1.75 亿参数
# ↓
# 微调（fine-tune）需要更新所有参数
# ↓
# 问题：
#   - 需要巨大的显存
#   - 训练很慢
#   - 存储多个版本很占空间
# ```
#
# ## LoRA 的解决方案
#
# ```
# 原始模型：冻结不动（不训练）
# ↓
# 加一个「小模块」（LoRA）来学习
# ↓
# 结果：
#   - 只训练小模块（参数少 100 倍）
#   - 显存占用少
#   - 可以保存多个小模块（切换方便）
# ```

# %%
# 导入需要的库
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# 设置中文显示（如果有问题可以注释掉）
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except:
    print("中文字体设置失败，使用英文")

print("✅ 库导入成功！")
print(f"PyTorch 版本: {torch.__version__}")

# %%
# =============================================================================
# 第2部分：最简单的例子 - 普通神经网络层
# =============================================================================

# 创建一个简单的线性层
d = 10  # 输入/输出维度

class NormalLayer(nn.Module):
    """普通的神经网络层"""
    def __init__(self, d):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d, d) * 0.01)  # 权重矩阵
    
    def forward(self, x):
        return x @ self.W  # 矩阵乘法: y = x·W

# 创建层
normal_layer = NormalLayer(d)

# 测试
x = torch.randn(1, d)  # 一个输入向量
y = normal_layer(x)

print(f"输入 x 的形状: {x.shape}")
print(f"输出 y 的形状: {y.shape}")
print(f"\n权重 W 的形状: {normal_layer.W.shape}")
print(f"权重 W 的参数数量: {normal_layer.W.numel()}")  # 10×10 = 100 个参数

# %%
# 可视化
plt.figure(figsize=(10, 3))

plt.subplot(1, 3, 1)
plt.imshow(x.detach().numpy(), cmap='coolwarm', aspect='auto')
plt.title('Input x (1×10)')
plt.colorbar()

plt.subplot(1, 3, 2)
plt.imshow(normal_layer.W.detach().numpy(), cmap='coolwarm')
plt.title('Weight W (10×10)')
plt.colorbar()

plt.subplot(1, 3, 3)
plt.imshow(y.detach().numpy(), cmap='coolwarm', aspect='auto')
plt.title('Output y (1×10)')
plt.colorbar()

plt.tight_layout()
plt.show()

print("\n📊 可以看到：x @ W = y")

# %% [markdown]
# # 第3部分：LoRA 的核心思想 - 低秩分解
#
# ## 关键观察
#
# 我们要学习的「变化」（ΔW）通常没那么复杂，可以用两个小矩阵相乘来近似：
#
# ```
# 原来：需要学习 ΔW (10×10 = 100 个参数)
# ↓
# LoRA：学习 A (10×2) 和 B (2×10)
#       然后 ΔW ≈ A @ B
# ↓
# 结果：只需要 10×2 + 2×10 = 40 个参数（节省了 60%）
# ```
#
# **关键：B 初始化为 0！**

# %%
class LoRALayer(nn.Module):
    """带 LoRA 的神经网络层"""
    def __init__(self, d, rank=2, alpha=4.0):
        super().__init__()
        
        # 原始权重（冻结，不训练）
        self.W = nn.Parameter(torch.randn(d, d) * 0.01, requires_grad=False)
        
        # LoRA 参数（可训练）
        self.lora_A = nn.Parameter(torch.randn(d, rank) * 0.01)  # 小随机值
        self.lora_B = nn.Parameter(torch.zeros(rank, d))         # ⚠️ 零初始化！
        
        self.rank = rank
        self.alpha = alpha
    
    def forward(self, x):
        # 原始输出
        y_base = x @ self.W
        
        # LoRA 增量（初始为 0，因为 B=0）
        delta_W = self.lora_A @ self.lora_B  # shape: (d, d)
        y_lora = x @ delta_W * (self.alpha / self.rank)
        
        return y_base + y_lora

# %%
# 创建 LoRA 层
lora_layer = LoRALayer(d, rank=2, alpha=4.0)

# 参数统计
w_params = lora_layer.W.numel()
lora_params = lora_layer.lora_A.numel() + lora_layer.lora_B.numel()

print("="*60)
print("参数对比：")
print(f"  原始权重 W: {w_params} 个参数（冻结，不训练）")
print(f"  LoRA (A+B): {lora_params} 个参数（可训练）")
print(f"  节省比例: {(1 - lora_params/w_params)*100:.1f}%")
print("="*60)

# %%
# 可视化 LoRA 分解
plt.figure(figsize=(12, 4))

plt.subplot(1, 4, 1)
plt.imshow(lora_layer.W.detach().numpy(), cmap='coolwarm')
plt.title('W (10×10)\nFrozen')
plt.colorbar()

plt.subplot(1, 4, 2)
plt.imshow(lora_layer.lora_A.detach().numpy(), cmap='coolwarm')
plt.title('A (10×2)\nTrainable')
plt.colorbar()

plt.subplot(1, 4, 3)
plt.imshow(lora_layer.lora_B.detach().numpy(), cmap='coolwarm')
plt.title('B (2×10)\n⚠️ Init as ZERO')
plt.colorbar()

plt.subplot(1, 4, 4)
delta_w = (lora_layer.lora_A @ lora_layer.lora_B).detach().numpy()
plt.imshow(delta_w, cmap='coolwarm')
plt.title('ΔW = A×B\n(10×10)')
plt.colorbar()

plt.tight_layout()
plt.show()

print("\n🔍 观察：B 初始为 0，所以 ΔW 也是 0（图是全蓝色）")

# %% [markdown]
# # 第4部分：关键问题 - 为什么 B 要初始化为 0？
#
# ## 零侵入初始化（Zero-Init）- 这是 LoRA 最重要的设计！
#
# 如果 B = 0：
# ```
# ΔW = A @ B = A @ 0 = 0
# ```
#   
# 初始输出：
# ```
# y = x @ W + x @ ΔW
#   = x @ W + x @ 0
#   = x @ W  ← 和原始模型完全一样！
# ```
#
# ## 好处
# 1. 训练开始时，模型行为和原始模型完全一致
# 2. 随着训练，B 慢慢学到有用的值
# 3. 可以验证实现是否正确（初始输出应该一样）

# 验证零侵入初始化
print("验证零侵入初始化：\n")

# 创建相同的 W
W = torch.randn(d, d) * 0.01

# 方式1：普通层
normal = NormalLayer(d)
normal.W.data = W.clone()

# 方式2：LoRA 层
lora = LoRALayer(d, rank=2)
lora.W.data = W.clone()

# 测试输入
x = torch.randn(1, d)

# 前向传播
y_normal = normal(x)
y_lora = lora(x)

# 计算差异
diff = torch.abs(y_normal - y_lora).max().item()

print(f"普通层输出前3个值: {y_normal[0, :3].detach().numpy()}")
print(f"LoRA层输出前3个值: {y_lora[0, :3].detach().numpy()}")
print(f"\n最大差异: {diff:.10f}")

if diff < 1e-6:
    print("\n✅ 完全一致！零侵入初始化成功！")
else:
    print("\n❌ 有差异，需要检查实现")

# 检查 B 是否为 0
print(f"\nB 矩阵是否为 0: {torch.allclose(lora.lora_B, torch.zeros_like(lora.lora_B))}")
print(f"B 矩阵的最大值: {lora.lora_B.abs().max().item():.10f}")

# %% [markdown]
# # 第5部分：动手实验 - 训练 LoRA
#
# 现在让我们实际训练一个 LoRA 层，看看参数如何变化！
#
# **任务**：学习一个简单的映射  
# **目标**：让 y = x * 2  （把输入翻倍）

# %%
# 创建 LoRA 模型
d = 10
model = LoRALayer(d, rank=2, alpha=4.0)

# 记录 B 的初始值
B_init = model.lora_B.clone().detach()
print(f"初始 ||B||: {torch.norm(B_init).item():.10f}")

# 创建优化器（只优化 LoRA 参数，不优化 W）
optimizer = torch.optim.Adam([model.lora_A, model.lora_B], lr=0.01)

# 训练
losses = []
b_norms = []  # 记录 B 的范数变化

print("\n开始训练...\n")

for step in range(200):
    # 生成随机输入
    x = torch.randn(32, d)
    
    # 目标：y = x * 2
    target = x * 2
    
    # 前向传播
    y = model(x)
    
    # 计算损失（均方误差）
    loss = ((y - target) ** 2).mean()
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # 记录
    losses.append(loss.item())
    b_norms.append(torch.norm(model.lora_B).item())
    
    if step % 50 == 0:
        print(f"Step {step:3d} | Loss: {loss.item():.6f} | ||B||: {b_norms[-1]:.6f}")

print("\n训练完成！")
print(f"最终 ||B||: {torch.norm(model.lora_B).item():.6f}")

# %%
# 可视化训练过程
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 损失曲线
axes[0].plot(losses, linewidth=2)
axes[0].set_xlabel('Training Steps')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training Loss Curve')
axes[0].grid(True, alpha=0.3)

# B 范数变化
axes[1].plot(b_norms, linewidth=2, color='green')
axes[1].set_xlabel('Training Steps')
axes[1].set_ylabel('||B||')
axes[1].set_title('B Matrix Norm (Growing from 0)')
axes[1].grid(True, alpha=0.3)

# B 矩阵对比
im = axes[2].imshow(model.lora_B.detach().numpy(), cmap='coolwarm')
axes[2].set_title('Trained B Matrix')
plt.colorbar(im, ax=axes[2])

plt.tight_layout()
plt.show()

print(f"\n🎯 可以看到 B 从 0 慢慢学习到有用的值！")
print(f"   初始: ||B|| = 0")
print(f"   最终: ||B|| = {b_norms[-1]:.4f}")

# %% [markdown]
# # 第6部分：交互实验 - 调整参数看效果
#
# ## 实验 1：Rank 的影响
#
# Rank 控制 LoRA 的「表达能力」：
# - **Rank 小** → 参数少，但可能学不好
# - **Rank 大** → 参数多，学得更好

# %%
def train_with_rank(rank, steps=200):
    """用指定的 rank 训练 LoRA"""
    model = LoRALayer(d=10, rank=rank, alpha=4.0)
    optimizer = torch.optim.Adam([model.lora_A, model.lora_B], lr=0.01)
    
    losses = []
    for step in range(steps):
        x = torch.randn(32, 10)
        target = x * 2
        y = model(x)
        loss = ((y - target) ** 2).mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
    
    params = model.lora_A.numel() + model.lora_B.numel()
    return losses, params

# 测试不同的 rank
ranks = [1, 2, 4, 8]
plt.figure(figsize=(10, 5))

for rank in ranks:
    losses, params = train_with_rank(rank)
    plt.plot(losses, label=f'rank={rank} ({params} params)', linewidth=2)

plt.xlabel('Training Steps')
plt.ylabel('Loss')
plt.title('Training with Different Ranks')
plt.legend()
plt.grid(True, alpha=0.3)
plt.yscale('log')  # 对数坐标看得更清楚
plt.show()

print("\n观察：")
print("  - rank 太小（1）：学得慢，最终损失高")
print("  - rank 适中（2-4）：学得快，效果好")
print("  - rank 大（8）：参数多，但这个简单任务用不到")

# %% [markdown]
# # 第7部分：总结
#
# ## ✅ 你学到了什么
#
# ### 1. LoRA 是什么
# - 用两个小矩阵（A, B）来近似大矩阵的变化（ΔW）
# - 只训练小矩阵，冻结原始权重
# - ΔW = A @ B
#
# ### 2. 为什么 B=0 很重要
# - 零侵入初始化
# - 保证初始输出和原始模型一致
# - 方便验证实现正确性
#
# ### 3. 关键参数
# - **rank**: 控制表达能力和参数量（常用 2-16）
# - **alpha**: 控制学习速度（常用 4）
#
# ### 4. 实际效果
# - 参数量减少 60%-99%
# - 训练速度更快
# - 显存占用更少
#
# ## 在实际项目中的用法
# ```python
# from peft import LoraConfig, get_peft_model
#
# lora_config = LoraConfig(
#     r=8,              # rank
#     lora_alpha=4.0,   # alpha
#     init_lora_weights=True  # 自动 B=0 初始化
# )
#
# model = get_peft_model(base_model, lora_config)
# ```
#
# ## 🎓 下一课预告
# - L-GRH 高速路
# - 什么是残差连接
# - 为什么需要高速路

print("="*60)
print("恭喜！你已经理解了 LoRA 的核心！ 🎉")
print("="*60)
print("\n💡 练习建议：")
print("  1. 试试改变任务（比如 y = x * 3 + 1）")
print("  2. 试试不同的 rank 和 alpha 组合")
print("  3. 观察 B 矩阵的变化模式")
print("\n准备好了就进入下一课：L-GRH 高速路")

# %%

