#!/usr/bin/env bash
# 作用：顺序复现实验种子42、43、44的SNN训练和CHB24测试。
# 输入：参数1为EDF根目录，参数2为STFT特征根目录；内存数据由原训练脚本管理。
# 输出：reproduced/seed42、seed43、seed44及logs/train_method_snn/，不覆盖归档models/。
set -e  # 一个实验失败即停止，保留原训练入口的错误。
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 定位提交目录。
python_bin="${PYTHON_BIN:-python3}"  # 可指定已安装依赖的Python解释器。
for seed in 42 43 44; do  # 使用核心实验的三个种子。
    "${python_bin}" "${project_dir}/code/train_method_snn.py" --workflow within-then-chb24 --patient ALL --mode cv --split-protocol cnn --raw-root "$1" --feature-root "$2" --source-root "${project_dir}/seizure-prediction-CNN-main" --cache-root "${project_dir}/data/method_snn_cache" --output-dir "${project_dir}/reproduced/seed${seed}" --seed "${seed}" --epochs 50 --batch-size 16 --learning-rate 0.0005 --hidden 64 --delta-threshold 0.05 --patience 10  # 显式指定原实验设置和新结果路径。
done  # 各种子完成101折后分别做CHB24最终测试。
