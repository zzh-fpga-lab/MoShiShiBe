# 仿 CNN 采样流程的帧差分 SNN

作用：保存仿 CNN 的帧差分 SNN 流程，先训练 CHB01～CHB23 中可划分患者的受试者内模型，再分别测试 CHB24。
输入：外部 CHB-MIT EDF、已有 METHOD STFT 特征，以及本目录附带的四个 CSV。
输出：本目录下的特征缓存、训练权重、逐窗预测、指标和日志；训练入口控制两个阶段的顺序。

源项目：`/media/zhaozihao/KODAK/xylo/提前30分钟预测`。
目标目录：`/media/zhaozihao/KODAK/xylo/提前30分钟预测/CNN仿照_SNN独立代码`。

## 执行流程

1. 只枚举 CHB01～CHB23；对可划分患者完成全部受试者内折训练。缺少有效特征、发作组不足或无阴性来源的患者记录原因并跳过。
2. 每轮打印训练集和验证集的敏感度、误报数、窗口误报率及窗口误报次数/小时，并保存到该折的历史 JSON。
3. 所有可划分患者的训练完整结束后，逐个加载每位患者每一折保存的最终模型，分别直接测试 CHB24。每个模型保留自己的导联顺序和编码阈值。
4. CHB24 不参与任何训练、验证、早停、阈值调整或模型选择；不再训练新的跨患者模型，不根据 CHB24 指标挑选模型。

这是固定留出 CHB24 的跨患者测试，各来源模型分别报告结果。阳性范围仍为发作前 35～5 分钟，28 秒一窗；CHB01 使用原方法的 22 导联，其他患者沿用各自原导联。STFT `(C, 55, 114)` → 帧差分事件 `(54, 2*C*114)` → 单支路 ALIF → 二分类。

当前训练入口使用 `method_frame_delta.py` 的帧差分 UP/DN 编码，阈值默认 0.05、隐藏神经元默认 64。`spike_encoding.py` 因间接导入保留，不是这版模型的实际输入编码。

## 指标口径

固定分类阈值为 0.5；以下指标在训练、验证的每轮历史和最终测试结果中使用相同字段：

| 指标 | JSON 字段 | 计算方式 |
| --- | --- | --- |
| 敏感度 | `sensitivity` | TP / (TP + FN)，即阳性窗口召回率，0～1 |
| 误报数 | `false_positives` | FP，预测为阳性的真实阴性窗口数 |
| 窗口误报率 | `false_positive_rate` | FP / (FP + TN)，0～1 |
| 窗口误报次数/小时 | `window_false_positives_per_hour` | FP / 阴性窗口累计小时数；累计小时数 = (FP + TN) × 28 / 3600 |

这些是窗口指标，未将连续阳性窗合并为报警事件。缺少对应类别时该项为 `null`，终端显示 `N/A`；没有验证集时显示验证阶段 `N/A`。训练集指标来自该轮各批次的在线预测，验证集指标来自轮末权重。原有准确率、F1、AUC 等继续输出。

## 运行

```bash
cd '/media/zhaozihao/KODAK/xylo/提前30分钟预测/CNN仿照_SNN独立代码'
python3 -m pip install -r code/requirements.txt
python3 code/train_method_snn.py
```

默认 `--workflow within-then-chb24 --patient ALL --mode cv --split-protocol cnn`：先全部受试者内训练，再用所有已完成模型测试 CHB24。默认最多 50 轮，保留原验证早停设置（patience=10）。训练中断后使用同一命令续训。若某一折训练失败，程序退出，不能把部分训练当作全部完成而提前测试 CHB24。

默认随机种子已改为 `43`，Python、NumPy 和 PyTorch 使用同一个种子，训练结果保存到 `models/method_snn_frame_delta_seed43/`，启动日志同时记录种子。种子 `42` 已于 2026-11-25 完成 101 折训练及 101 个模型的 CHB24 测试，原结果保留在 `models/method_snn_frame_delta/`，完成日志为 `logs/train_method_snn/training_20261125_134804_687766.log`。若通过 `--seed` 使用其他种子，请同时通过 `--output-dir` 指定对应结果目录。

原始 EDF 和已有特征默认从本目录的父项目读取，不需要复制数据。

直接启动时，脚本自动将当前 Python 环境的 `torch/lib` 加入 `LD_LIBRARY_PATH`，并在导入 NumPy／PyTorch 前使用原解释器和原参数重启一次，供 oneMKL 定位 `libtorch_cpu.so`。无需手动添加环境变量前缀。

仅训练 CHB01 第一折、一轮：

```bash
python3 code/train_method_snn.py --workflow within --patient chb01 --fold 1 --epochs 1
```

只用已保存的 CHB01～CHB23 模型测试 CHB24，不进行训练：

```bash
python3 code/train_method_snn.py --workflow chb24 --seed 42 --output-dir models/method_snn_frame_delta
```

重新生成本目录特征（可选）：

```bash
python3 code/raw_to_features.py --patient chb01 --feature-method method_stft \
  --input-root '/media/zhaozihao/KODAK/xylo/提前30分钟预测/ECG_data/1.0.0'
```

随后训练时使用 `--feature-root data/features`。采样表补充 `24,22,,,1,1`，供 CHB24 分组发现读取；CHB24 最终测试只用非扩增阳性窗。

验证命令：

```bash
cd code
python3 -m unittest -v test_method_snn_workflow
```

测试使用临时合成 STFT 和小型 ALIF 模型，验证指标公式、两轮输出与历史、CHB24 训练隔离、阶段顺序、训练失败不会进入最终测试，以及加载已保存模型推理时不创建优化器、不修改源权重；临时数据和结果自动删除。

## 默认路径总览

下表相对路径均以本目录为根。EDF、原特征、权重和历史训练结果未复制。

| 路径 | 作用、输入与输出 |
| --- | --- |
| `code/Function/__init__.py` | # 作用：标识 EEG 预处理、编码、数据集、模型与评估函数包。 # # 输入：由 code/ 下的脚本导入；本文件不直接读取外部数据。 # 输出：无独立文件输出；具体函数返回值见同目录各模块。 |
| `code/Function/band_power_features.py` | 作用：用 Welch 谱计算 14 维特征，并由历史窗口求多尺度变化趋势。  输入：内存中的 EEG 数组、采样率或五频段功率数组；无直接磁盘读取。 输出：每通道 14 维谱特征及旧版归一化数组；本模块不写文件。 |
| `code/Function/evaluation_metrics.py` | 作用：计算逐窗分类指标和发作事件报警指标。  输入：内存中的标签、预测概率、窗口元数据及评估阈值；无直接磁盘读取。 输出：指标字典返回值；本模块不写文件。 |
| `code/Function/ica_artifact_removal.py` | 作用：提供 EEG ICA 拟合、成分总览/检查与手动剔除函数，供特征预处理调用。  输入：内存中的 MNE Raw 对象、成分索引和可选参考通道；剔除须人工确认。 输出：内存中的 ICA 对象、总览/检查图或清理后的 Raw 副本；不读写磁盘文件。 |
| `code/Function/method_frame_delta.py` | 作用：把单个 METHOD STFT 窗口的相邻时间帧差分编码成二值 Delta 事件。  输入：内存中的 (导联, 时间帧, 频点) METHOD 对数振幅张量及差分阈值。 输出：内存中的 (时间帧-1, 2×导联×频点) 上升/下降布尔事件；不读写磁盘。 |
| `code/Function/method_snn_dataset.py` | 作用：按原仓库 CHB-MIT CSV 构造发作前与发作间期的 METHOD STFT 窗口。  输入：内存中的患者编号，原始 EDF、seizure_summary/segmentation/special_interictal/sampling CSV，以及已保存的 METHOD 特征。 输出：内存中的分组与 PyTorch Dataset；阳性首次读取时缓存到 data/method_snn_cache/{patient}/。 |
| `code/Function/method_snn_model.py` | 作用：提供 METHOD STFT 与帧内 Delta-only 两种 ALIF 模型；当前训练入口使用帧内 Delta。  输入：内存中的 STFT (batch, 导联, 55, 114) 或帧差分 (batch, 54, 2×导联×114)。 输出：内存中的二分类 logits (batch, 2)；本模块不读写磁盘。 |
| `code/Function/method_stft_features.py` | 作用：按 METHOD.md 的 CHB-MIT 频点规则生成 28 秒窗 STFT，并派生旧链所需的五频段数据。  输入：内存中的 MNE Raw 或同接口对象，采样率 256 Hz，通道信号以伏特为单位。 输出：内存中的逐窗时频张量、功率投影及元数据；本模块不读写磁盘。 |
| `code/Function/npz_io.py` | 作用：原子保存预处理和脉冲编码生成的 NPZ 文件。  输入：目标路径及内存中的数组字典。 输出：指定路径的压缩 NPZ 文件。 |
| `code/Function/pre_process_data.py` | 作用：计算 EEG 窗口起点，并对窗口信号做去趋势和滤波。  输入：内存中的 EEG 通道 x 采样点数组、采样率与窗口参数。 输出：窗口起点或滤波后数组返回值；本模块不直接读写 EDF 文件。 |
| `code/Function/seizure_dataset.py` | 作用：解析发作摘要、对齐脉冲历史，并构造带预测标签的样本。  输入：调用方提供的 summary_root/{patient}/{patient}-summary.txt 和     data_root/spike/{patient}/*_spike.npz；默认根目录由训练脚本指定。 输出：记录列表、状态/变化张量及标签等内存返回值；本模块不写文件。 |
| `code/Function/spike_encoding.py` | 作用：把归一化五频段功率编码为 TTFS 状态和阈值化 Delta 脉冲。  输入：内存中的 normalized (windows, channels, bands) 数组及编码参数。 输出：布尔脉冲数组 (windows, bins, 3 * channels * bands)；本模块不写文件。 |
| `code/raw_to_features.py` | 作用：默认按 METHOD.md 从 EDF 提取 STFT 特征；可显式使用旧频段功率与人工 ICA。  输入：默认 ECG_data/1.0.0/{patient}/*.edf；可指定 EDF、方法和人工 ICA 成分。 输出：默认 data/features/{patient}/*_features.npz；首次覆盖旧文件时写入 data/features_before_method/ 或 data/features_before_ica/。 |
| `code/train_method_snn.py` | 训练与最终测试入口；输入为父项目 EDF／特征和本目录 CSV，内存批次 `(B,54,2*C*114)`，输出为各折权重、历史、预测、指标和 CHB24 迁移结果。 |
| `code/requirements.txt` | 第三方依赖列表；输入为 pip 安装命令，输出到当前 Python 环境。 |
| `seizure-prediction-CNN-main/sampling_CHBMIT.csv` | 患者采样重叠参数；训练读取，不写回。 |
| `seizure-prediction-CNN-main/copy-to-CHBMIT-folder/seizure_summary.csv` | 发作时间表；训练读取，不写回。 |
| `seizure-prediction-CNN-main/copy-to-CHBMIT-folder/segmentation.csv` | 阴性来源列表；训练读取，不写回。 |
| `seizure-prediction-CNN-main/copy-to-CHBMIT-folder/special_interictal.csv` | 特殊阴性区间；训练读取，不写回。 |
| `../ECG_data/1.0.0/{patient}/*.edf` | 训练默认 EDF 输入，位于父项目。 |
| `../data/features/{patient}/*_features.npz` | 训练默认特征输入，位于父项目。 |
| `data/features/{patient}/*_features.npz` | 本目录预处理入口的默认特征输出；训练需通过参数选用。 |
| `data/features_before_method/`、`data/features_before_ica/` | 预处理覆盖旧特征时生成的备份。 |
| `data/method_snn_cache/{patient}/` | 训练过程中生成的特征缓存。 |
| `models/method_snn_frame_delta_seed43/{patient}/{mode}/{split_protocol}/` | 默认种子 43 的训练权重、检查点、历史、预测和指标输出。 |
| `models/method_snn_frame_delta_seed43/within_summary.json` | 全部受试者内完成折数、无法划分患者及跳过原因。 |
| `models/method_snn_frame_delta_seed43/chb24_transfer/{source_patient}/fold_XX.json` | 每个已训练模型在 CHB24 上的独立指标；同目录保存逐窗预测 CSV。 |
| `models/method_snn_frame_delta_seed43/chb24_transfer_summary.json` | 汇总所有来源模型在 CHB24 上的测试结果。 |
| `models/method_snn_frame_delta_seed43/run_state.json` | 两阶段任务状态、已完成折及当前日志路径。 |
| `models/method_snn_frame_delta/` | 已完成的种子 42 结果，保留原权重、历史、预测、指标与运行状态。 |
| `code/test_method_snn_workflow.py` | 测试入口；临时输入为合成 STFT 和模型，临时输出为历史与预测，测试后自动删除。 |
| `logs/train_method_snn/` | 带时间的终端训练日志输出。 |
| `README.md` | 本复制目录的流程、运行和默认路径说明。 |

