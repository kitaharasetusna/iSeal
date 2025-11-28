#!/bin/bash
# 进入脚本所在目录（项目根）
cd "$(dirname "$0")"

# 把根目录加入 PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Running Amber 7B unlearn experiment..."
python3 experiments/unlearn_driver.py