# SNN 三随机种子复现提交

作用：提交帧差分 ALIF SNN 的代码、数据构造入口及随机种子 42、43、44 的完整最终实验结果。
输入：外部 CHB-MIT EDF、附带 CSV 标注、METHOD STFT 特征和随机种子。
输出：原始归档结果位于 `models/`；复跑结果位于 `reproduced/`；终端日志位于 `logs/train_method_snn/`。

本提交只包含 SNN；`seizure-prediction-CNN-main/` 仅存储沿用的数据标注 CSV、采样表与来源许可，不包含 CNN 训练代码或 CNN 实验结果。

## 已完成实验

| 随机种子 | 结果目录 | 受试者内训练/测试 | CHB24最终测试 |
| --- | --- | --- | --- |
| 42 | `models/method_snn_frame_delta/` | 101折 | 101模型 |
| 43 | `models/method_snn_frame_delta_seed43/` | 101折 | 101模型 |
| 44 | `models/method_snn_frame_delta_seed44/` | 101折 | 101模型 |

各组均为20个实际可用来源患者ID；CHB01和CHB21是同一受试者的不同记录，不能称为20位独立自然人。候选来源ID为CHB01～23，chb11/12因事件或阴性不足跳过，chb17缺少METHOD特征；CHB24只用于最终测试。

阳性片段为发作前35～5分钟，窗口28秒，采样256Hz。STFT为55帧×114频点；对处理后对数幅值做相邻帧差分，大于0.05为UP、小于−0.05为DN，共54步；可训练输入投影→64个固定本征参数ALIF→时间均值→分类读出。每窗口重置ALIF状态。

采用原CNN窗口划分协议：留一发作作测试，阴性按CSV顺序分折，剩余阴性确定性欠采样；训练/验证按类内顺序75%/25%切分，验证总数截为4的倍数。允许同EDF窗口跨集合，训练/验证含重叠扩增；结果不能表述为严格EDF隔离评估。

三组均为Adam、lr=0.0005、batch=16、最多50轮、patience=10；用最小验证损失选择最终权重。种子在整次任务开始设置，PyTorch、NumPy和Python随机状态随检查点恢复。固定分类阈值0.5。误报/小时是误报窗口数除以阴性窗口小时数，未合并报警事件。

## 环境和运行

使用Python 3.10，在仓库目录执行：

```bash
python3 -m pip install -r code/requirements.txt
```

`environment_observed.json` 是本次整理时观测的依赖版本，供环境对照；历史训练没有归档完整依赖锁文件，因此不声称这些版本是原训练时的完整锁定环境，也不保证不同环境逐位相同结果。

准备有权使用的原始数据，使EDF路径为 `/你的目录/CHBMIT/chb01/chb01_01.edf` 等。原始EEG与大型特征不随Git仓库提交。原始数据说明和下载入口：https://physionet.org/content/chbmit/1.0.0/ 。请使用原始版本1.0.0；不在代码中自动下载。

### 1. 数据构造

```bash
python3 construct_features.py /你的目录/CHBMIT
```

脚本依照 `data/input_inventory.json` 中整理时现有的特征文件清单，调用原 `code/raw_to_features.py` 生成 `data/features/`，不对缺失特征的患者自行补齐。EDF目录还需要保留跨文件阳性片段所需的前一编号文件。清单记录的是当前原数据目录的可见文件名/大小，不是历史运行时已固定的内容快照；不能据此宣称历史数据已逐文件校验。

### 2. 训练与评估三个种子

```bash
bash run_three_seeds.sh /你的目录/CHBMIT "$PWD/data/features"
```

已有同方法特征时，第二个参数可直接指定现有特征根目录。三个种子依次运行；每个种子先完成全部受试者内模型，再加载各最佳模型只推理CHB24，CHB24不用于验证、早停或阈值调整。同命令中断续训；复跑输出写 `reproduced/seed42`、`seed43`、`seed44`，不覆盖 `models/` 归档。

单患者一折一轮检查入口：

```bash
python3 code/train_method_snn.py --workflow within --patient chb01 --fold 1 --epochs 1 --seed 42 --raw-root /你的目录/CHBMIT --feature-root "$PWD/data/features" --source-root "$PWD/seizure-prediction-CNN-main" --output-dir "$PWD/reproduced/smoke_seed42"
```

### 3. 统计已完成的三个种子结果

```bash
python3 summarize_results.py
```

无需读取EEG或模型即可得到 `results_summary.json`。先对每个种子的101折/模型等权平均，再计算三种子的均值和样本标准差；种子间标准差不等于折间标准差。

### 4. 流程测试

```bash
export LD_LIBRARY_PATH="$(python3 -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("torch").origin).parent/"lib")')${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
cd code
python3 -m unittest -v test_method_snn_workflow
```

测试只用临时合成STFT和小型模型；输入、预测和检查点在临时目录创建并自动删除，不训练真实EEG。

## Git与历史记录说明

本提交从当前整理版本开始记录Git历史。原始训练发生于2026年11～12月，保留其真实日志和报告；原目录此前没有Git提交，不能用本次首次提交替代或伪称“全程Git管理”。历史代码版本也未逐次归档，本包是当前源码快照。

归档结果中的绝对路径、`run_state.json` 和日志保留原文，以便审计；他人机器上这些路径不作为运行入口。使用本页命令显式传入自己的数据路径。旧 `ORIGINAL_README.md` 保留原说明，路径与旧默认种子叙述以本README为准。

最终权重、逐折历史、概率CSV、指标JSON和原始日志全部提交；约1.4GiB的Adam续训检查点及大型数据缓存仅留原项目本地，不影响审阅最终实验结果。最终权重可供推理，不代表训练优化器状态；复跑新实验仍由原脚本保存检查点。

## 默认路径总览

| 路径 | 作用、输入、输出 |
| --- | --- |
| `README.md` | 本次提交的主说明，含环境、数据、运行、种子与统计口径。 |
| `ORIGINAL_README.md` | 原SNN项目说明快照，含现有各功能模块的默认路径和内存输入输出。 |
| `code/requirements.txt` | 原依赖列表，输入pip命令，输出当前Python环境依赖。 |
| `environment_observed.json` | 整理时当前环境版本；不是原训练环境锁文件。 |
| `construct_features.py` | 内存输入文件清单及EDF根路径；逐文件调用原预处理；输出 `data/features/`。 |
| `run_three_seeds.sh` | 输入EDF/特征根目录；调用原训练入口；输出三组新训练和CHB24结果。 |
| `summarize_results.py` | 内存输入轻量最终指标JSON；输出终端统计和 `results_summary.json`。 |
| `code/raw_to_features.py` | 输入EDF；内存输出STFT张量并写NPZ；本实验用method_stft，不进行ICA。 |
| `code/train_method_snn.py` | 输入分组、54步事件批次；内存训练模型、验证和推理；输出权重、概率、历史、指标、续训检查点和日志。 |
| `code/Function/method_snn_dataset.py` | 输入CSV/EDF/特征目录；内存输出窗口引用和按批Dataset；写事件与裁剪缓存。 |
| `code/Function/method_stft_features.py` | 内存输入28秒EEG；输出处理后的STFT及元数据，不直接写盘。 |
| `code/Function/method_frame_delta.py` | 内存输入STFT；输出54步UP/DN事件，不写盘。 |
| `code/Function/method_snn_model.py` | 内存输入事件批次；输出二分类logits，不直接写盘。 |
| `code/Function/evaluation_metrics.py` | 内存输入标签/概率；输出指标字典。 |
| `code/Function/` 其他模块 | 保留原模块间导入依赖，逐模块说明见 `ORIGINAL_README.md`。旧TTFS编码不是本实验实际模型输入。 |
| `code/test_method_snn_workflow.py` | 输入临时合成STFT、标签与小模型；测试阶段顺序、敏感度/误报、CHB24隔离；临时结果自动清理。 |
| `seizure-prediction-CNN-main/` | 仅标注、采样CSV和继承的许可证；不含CNN模型代码。 |
| `data/input_inventory.json` | 原运行配置指向的现有数据目录清单，记录当前文件名和原始EDF大小。 |
| `data/features/`、`data/method_snn_cache/` | 本地生成的大型STFT与窗口缓存，Git忽略。 |
| `models/method_snn_frame_delta*/` | 三个种子完整最终权重、逐折历史/指标、概率CSV、阶段汇总和完成状态。 |
| `models/*/chb24_transfer/` | 各来源模型在同一份CHB24上的独立最终指标与预测。 |
| `logs/train_method_snn/*.log` | 启动及分段续训真实日志；失败和恢复记录不删改。 |
| `results_summary.json` | 三个种子逐组均值与种子间标准差。 |
| `reproduced/` | 新训练与检查点输出，Git忽略，不覆盖归档。 |
| `THIRD_PARTY.md` | 代码、标注、模型框架来源说明。 |
| `.gitignore` | 忽略数据、缓存、临时结果、字节码与训练中间检查点。 |
| `verification.txt` | 本次提交整理的合成流程测试结果。 |
