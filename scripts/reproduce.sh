#!/bin/bash
# MVP-1 一键复现脚本

set -e

echo "=========================================="
echo "MVP-1 一键复现"
echo "=========================================="
echo ""

# 检查环境
if [[ -z "$CONDA_DEFAULT_ENV" ]] || [[ "$CONDA_DEFAULT_ENV" != "ai_poc" ]]; then
    echo "请先激活 conda 环境："
    echo "  conda activate ai_poc"
    exit 1
fi

# 检查数据
if [ ! -d "data/swde" ] || [ ! -d "data/mbpp" ]; then
    echo "数据未找到，正在下载..."
    python scripts/download_data.py --data-dir ./data --datasets all
fi

echo ""
echo "=========================================="
echo "Step 1: 运行集成测试"
echo "=========================================="
python tests/test_invariants.py

echo ""
echo "=========================================="
echo "Step 2: Baseline 训练（JSON 抽取）"
echo "=========================================="
python scripts/train_baseline.py \
    --config configs/default.yaml \
    --task json_extraction \
    --output-dir outputs/step1_baseline_json \
    --max-steps 1000

echo ""
echo "=========================================="
echo "Step 3: Baseline 训练（代码问题）"
echo "=========================================="
python scripts/train_baseline.py \
    --config configs/default.yaml \
    --task code_problems \
    --output-dir outputs/step1_baseline_code \
    --max-steps 1000

echo ""
echo "=========================================="
echo "复现完成！"
echo "=========================================="
echo ""
echo "结果保存在："
echo "  - outputs/step1_baseline_json/"
echo "  - outputs/step1_baseline_code/"
echo ""
echo "训练日志："
echo "  - outputs/*/training_stats.json"
echo ""

