# 来源说明

作用：列出本次提交保留的既有来源和许可材料。
输入：当前SNN代码、原CNN数据标注及Python依赖；输出：来源声明，不生成实验结果。

- SNN代码逐文件复制自本工作区 `CNN仿照_SNN独立代码/code/`，当前快照未重写算法；原文件头和注释均保留。原目录没有历史Git提交，因此本包不宣称具有早期版本归属记录。
- `seizure-prediction-CNN-main/` 下四个CSV来自既有同名原项目，用于采样和标注。原CNN本地保存的GNU GPLv3许可证复制到该子目录 `LICENSE`；这不等于给第三方框架重新授权。本包不包含CNN模型和实验结果。
- ALIF神经元实现依赖Rockpool的 `rockpool.nn.modules.aLIFTorch`；模型训练依赖PyTorch，信号读取依赖MNE，数值与STFT依赖NumPy/SciPy；它们由 `code/requirements.txt` 安装，遵循各自许可。
- CHB-MIT EEG不包含在仓库中。原始数据与使用条件见 https://physionet.org/content/chbmit/1.0.0/ 。
- 当前方法的STFT、Delta、模型与划分说明见README和原代码。报告中的来源引用应与本文件一致。
