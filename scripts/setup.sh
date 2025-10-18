#!/bin/bash
# MVP-1 环境设置脚本

set -e

echo "=========================================="
echo "MVP-1 环境设置"
echo "=========================================="
echo ""

# 检查 conda 环境
if ! command -v conda &> /dev/null; then
    echo "错误：未找到 conda。请先安装 Anaconda 或 Miniconda。"
    exit 1
fi

# 创建或更新 conda 环境
echo "正在创建/更新 conda 环境 'ai_poc'..."
if conda env list | grep -q "^ai_poc "; then
    echo "环境已存在，更新中..."
    conda env update -f config.yaml --prune
else
    echo "创建新环境..."
    conda env create -f config.yaml
fi

echo ""
echo "激活环境："
echo "  conda activate ai_poc"
echo ""

# 创建数据目录
echo "创建数据目录..."
mkdir -p data/swde data/mbpp data/humaneval
mkdir -p outputs logs

# 下载数据
echo ""
echo "是否现在下载数据集？(y/n)"
read -r response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    echo "激活环境并下载数据..."
    conda run -n ai_poc python scripts/download_data.py --data-dir ./data --datasets all
else
    echo "跳过数据下载。稍后可运行："
    echo "  conda activate ai_poc"
    echo "  python scripts/download_data.py"
fi

echo ""
echo "=========================================="
echo "设置完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "  1. conda activate ai_poc"
echo "  2. python tests/test_invariants.py  # 运行集成测试"
echo "  3. python scripts/train_baseline.py  # 开始 Step 1 训练"
echo ""

