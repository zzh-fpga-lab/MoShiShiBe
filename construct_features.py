"""作用：依照提交时记录的特征文件清单，从EDF重新生成METHOD STFT。
输入：命令行EDF根目录和data/input_inventory.json；内存只保存文件名与子进程参数。
输出：data/features/下的STFT；实际频谱内存输入输出沿用code/raw_to_features.py。
"""

import json  # 读取原特征目录清单。
from pathlib import Path  # 构造本仓库路径。
import subprocess  # 调用原始单EDF预处理入口。
import sys  # 复用当前解释器与EDF目录参数。

ROOT = Path(__file__).resolve().parent  # 本提交项目目录。
inventory = json.loads((ROOT / 'data/input_inventory.json').read_text())['42']  # 三组实验共用同一特征目录。
for feature in inventory['feature_files']:  # 只构造清单中存在的特征，保留原有可用文件范围。
    path = Path(feature)  # 患者目录与特征文件名。
    filename = path.name.removesuffix('_features.npz') + '.edf'  # 恢复原始EDF文件名。
    subprocess.run([sys.executable, str(ROOT / 'code/raw_to_features.py'), '--patient', path.parent.name, '--file', filename, '--input-root', sys.argv[1], '--output-root', str(ROOT / 'data'), '--feature-method', 'method_stft'], check=True)  # 原算法、原文件生成STFT，不额外增加预处理。
