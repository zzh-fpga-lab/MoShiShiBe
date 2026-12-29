"""作用：原子保存预处理和脉冲编码生成的 NPZ 文件。

输入：目标路径及内存中的数组字典。
输出：指定路径的压缩 NPZ 文件。
"""

import os  # 用原子替换提交完整文件。
from pathlib import Path  # 统一处理输入输出路径。
import tempfile  # 先写同目录临时文件。

import numpy as np  # 保存压缩数组。


def save_npz(path, arrays):  # 两个阶段共用同一保存方式。
    """Write an NPZ atomically so interrupted runs do not leave partial output."""
    path = Path(path)  # 接受字符串或 Path 路径。
    path.parent.mkdir(parents=True, exist_ok=True)  # 确保患者输出目录存在。
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:  # 同目录保证可原子替换。
        temporary = Path(tmp.name)  # 保留临时路径以便异常时清理。
        try:  # 保存失败时清理未完成文件。
            np.savez_compressed(tmp, **arrays)  # 写入特征或脉冲数组。
        except BaseException:  # 包括中断，避免留下无效缓存。
            temporary.unlink(missing_ok=True)  # 删除未提交的临时文件。
            raise  # 将原始错误交给调用方处理。
    os.replace(temporary, path)  # 仅在完整写入后替换目标文件。
