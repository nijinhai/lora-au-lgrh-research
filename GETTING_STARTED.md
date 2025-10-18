# 🚀 MVP-1 快速上手指南

欢迎使用 MVP-1！本指南将帮助你在 **5 分钟内**完成环境设置并运行第一个测试。

## 📋 前提条件检查

在开始之前，确保你有：

- ✅ Anaconda 或 Miniconda（[下载](https://docs.conda.io/en/latest/miniconda.html)）
- ✅ NVIDIA GPU（推荐 GTX 1660 6GB 或更好）
- ✅ CUDA 12.1（或兼容版本）
- ✅ ~10GB 磁盘空间（模型 + 数据）

检查 CUDA：
```bash
nvidia-smi
```

## ⚡ 5 分钟快速开始

### Step 1: 克隆/进入项目目录
```bash
cd D:\ai_poc  # 你的项目路径
```

### Step 2: 激活环境
```bash
# 环境已经创建好了
conda activate ai_poc
```

如果环境不存在，运行：
```bash
conda env create -f config.yaml
conda activate ai_poc
```

### Step 3: 运行快速测试
```bash
python scripts/quick_test.py
```

你应该看到：
```
🎉 所有测试通过！项目基本功能正常。
通过: 6/6
```

**恭喜！** 基础环境已就绪。

## 🎯 接下来做什么？

### 选项 A: 立即体验训练（使用 dummy 数据）

适合：想快速看到训练运行

```bash
# 1. 创建 dummy 数据（已在 download_data.py 中实现）
python scripts/download_data.py --datasets swde

# 2. 开始训练（小规模测试）
python scripts/train_baseline.py \
    --config configs/default.yaml \
    --task json_extraction \
    --output-dir outputs/test_run \
    --max-steps 10
```

预期：在几分钟内完成 10 步训练，验证流程正常。

### 选项 B: 完整数据集准备

适合：准备正式实验

```bash
# 下载所有数据集（需要时间和网络）
python scripts/download_data.py --data-dir ./data --datasets all

# 这会下载：
# - Pythia-160m 模型 (~300MB)
# - MBPP 数据集 (~10MB)
# - HumanEval 数据集 (~5MB)
# - SWDE dummy 数据（真实数据需手动下载）
```

等待完成后：
```bash
# 运行集成测试
python tests/test_invariants.py

# 开始完整训练
python scripts/train_baseline.py \
    --config configs/default.yaml \
    --task code_problems \
    --output-dir outputs/step1_baseline
```

### 选项 C: 一键复现脚本

适合：已下载数据，想完整复现

```bash
bash scripts/reproduce.sh
```

这会：
1. 运行集成测试
2. 训练 JSON 抽取任务（1000 步）
3. 训练代码生成任务（1000 步）
4. 生成结果报告

## 📚 学习路径

### 1️⃣ 理解架构（10 分钟）
阅读：
- [`README.md`](README.md) - 项目总览
- [`mvp-1.txt`](mvp-1.txt) - 5 件核心事项
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) - 详细设计

### 2️⃣ 探索代码（30 分钟）
按顺序查看：
1. `configs/default.yaml` - 所有超参数
2. `src/models/backbone.py` - Transformer 主干
3. `src/models/lora_au.py` - LoRA-AU 实现
4. `src/models/lgrh.py` - L-GRH 高速路
5. `src/training/loop.py` - 训练循环

### 3️⃣ 运行实验（1-2 小时）
```bash
# Step 1: Baseline（当前阶段）
python scripts/train_baseline.py --task json_extraction

# Step 2: AU + L-GRH（待实现）
# python scripts/train_with_au_lgrh.py

# Step 3: Full（待实现）
# python scripts/train_full.py
```

## 🔧 常见问题

### Q1: conda activate ai_poc 失败？
```bash
# 初始化 conda（仅需一次）
conda init powershell  # Windows PowerShell
# 或
conda init bash        # Linux/Mac

# 重启终端后再试
conda activate ai_poc
```

### Q2: CUDA out of memory？
修改 `configs/default.yaml`:
```yaml
training:
  batch_size: 1              # 已经是最小
  gradient_accumulation_steps: 64  # 增加累积步数
  
model:
  seq_len: 256               # 减少序列长度（从 512）
```

### Q3: 下载数据太慢？
```bash
# 使用国内镜像（如果可用）
export HF_ENDPOINT=https://hf-mirror.com

# 或手动下载后放到 ~/.cache/huggingface/
```

### Q4: SWDE 数据在哪？
SWDE 不在 HuggingFace 上，当前使用 dummy 数据。

真实数据：
- 官方：https://www.cs.uic.edu/~bing/swde/
- 论文：http://www.vldb.org/pvldb/vol4/p141-hao.pdf

或先用 MBPP/HumanEval（代码任务）进行实验。

### Q5: 训练很慢？
正常！在 GTX 1660 上：
- Step 1 Baseline: ~5-10 秒/步
- 1000 步 ≈ 1.5-3 小时

优化建议：
1. 确保使用 GPU（检查 `device: cuda`）
2. 启用 FP16（已默认开启）
3. 启用 gradient checkpointing（已默认开启）
4. 减少 `max_steps` 先快速验证

## 📊 监控训练

### 使用 TensorBoard
```bash
# 启动 TensorBoard（新终端）
conda activate ai_poc
tensorboard --logdir logs

# 浏览器访问：http://localhost:6006
```

### 查看日志
```bash
# 训练统计
cat outputs/step1_baseline/training_stats.json

# 实时查看（训练时）
tail -f outputs/step1_baseline/training_stats.json
```

## 🎓 进阶主题

### 自定义配置
```bash
# 复制默认配置
cp configs/default.yaml configs/my_experiment.yaml

# 修改你的配置
vim configs/my_experiment.yaml

# 使用自定义配置训练
python scripts/train_baseline.py --config configs/my_experiment.yaml
```

### 添加新任务
参考：
- `src/tasks/json_extraction/` - JSON 抽取示例
- `src/tasks/code_problems/` - 代码生成示例

创建 `src/tasks/your_task/` 并实现：
- `dataset.py` - 数据加载
- `verifier.py` - 验证逻辑

### 修改模型
当前 Step 1 使用纯 Transformer。

Step 2 将启用：
- LoRA-AU（已实现，待集成）
- L-GRH（已实现，待集成）

参考 `src/models/` 了解实现细节。

## 🆘 获得帮助

1. **查看文档**：
   - [`README.md`](README.md)
   - [`PROJECT_STATUS.md`](PROJECT_STATUS.md)
   - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

2. **运行测试**：
   ```bash
   python scripts/quick_test.py
   python tests/test_invariants.py
   ```

3. **检查日志**：
   ```bash
   cat outputs/*/training_stats.json
   ```

4. **提 Issue**（如果是 bug）

## ✅ 检查清单

开始训练前，确保：

- [ ] conda 环境已激活（`conda activate ai_poc`）
- [ ] 快速测试全部通过（`python scripts/quick_test.py`）
- [ ] GPU 可用（`nvidia-smi` 显示正常）
- [ ] 数据已下载（至少有 dummy 数据）
- [ ] 配置文件符合需求（`configs/default.yaml`）
- [ ] 有足够磁盘空间（~10GB）

## 🎉 准备就绪！

现在你可以：

```bash
# 🚀 开始你的第一次训练！
python scripts/train_baseline.py \
    --config configs/default.yaml \
    --task json_extraction \
    --output-dir outputs/my_first_run \
    --max-steps 100
```

享受实验！🔬

---

**需要帮助?** 查看 [`README.md`](README.md) 或 [`PROJECT_STATUS.md`](PROJECT_STATUS.md)

