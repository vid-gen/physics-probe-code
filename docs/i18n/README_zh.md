<div align="center">

# What Do Foundation Models Know About Physics?

**基础模型了解多少物理？——冻结表征中的物理信息、观测依赖与预测依赖。**

[English](../../README.md) | 简体中文

<p>
  <img src="../../assets/badges/homepage.svg" alt="Homepage — 链接待补">
  <img src="../../assets/badges/arxiv.svg" alt="arXiv — 链接待补">
  <img src="../../assets/badges/huggingface.svg" alt="Hugging Face — 链接待补">
</p>

项目主页、论文和实验产物的链接将在发布时补充。

[快速开始](#快速开始) · [实验入口](#实验入口) · [数据与模型](#数据与模型) · [文档](#文档)

</div>

本仓库提供论文 *What Do Foundation Models Know About Physics?* 的特征提取、读出器训练、评估与表征编辑代码，以及用于复算论文结果的实验记录。

<p align="center">
  <a href="../../assets/introduction.pdf">
    <img src="../../assets/introduction.png" width="100%" alt="模型家族与物理任务总览：物理信息的读出、迁移与使用。">
  </a>
</p>

我们围绕四个问题展开研究：

- **哪些物理信息可以被读出？** 从冻结特征中恢复物体属性、物理状态和动力学参数。
- **哪些观测信息起作用？** 改变时间顺序、视角、形状和材质，对比固定读出器与重新拟合的读出器。
- **哪些信息支持事件判断与未来状态预测？** 评估物理一致性、碰撞、未来运动和原生深度输出。
- **编辑表征会改变预测吗？** 删除或交换与物理变量关联的表征成分，观察固定读出器和原生预测的变化。

## 快速开始

两个示例可使用 **Python 3.12–3.14 和 NumPy 在 CPU 上运行**，所需输入文件已随仓库提供。

```bash
git clone https://github.com/vid-gen/physics-probe-code.git
cd physics-probe-code
```

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-demo.txt
.venv/bin/python examples/native_readout.py --output-dir outputs/native
.venv/bin/python examples/replay_observation_controls.py --output-dir outputs/observation
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe examples/native_readout.py --output-dir outputs/native
.\.venv\Scripts\python.exe examples/replay_observation_controls.py --output-dir outputs/observation
```

| 示例 | 运行内容 | 输出 |
|---|---|---|
| 原生预测读出器 | 将已训练的摩擦和旋转读出器应用于八个测试样本的保存特征 | 预测值与对比摘要 |
| 观测控制结果复算 | 从已发布的逐样本预测重新计算回归与分类指标 | 表19和图5的数值对比 |

两个示例均将 CSV/JSON 结果写入 `outputs/`，并报告数值对比是否通过。
预期结果为八个读出预测通过对比、表19的648个单元一致。图5保留三处已记录的末位显示差异，详情见[运行验证结果](../../VALIDATION.md)。

第一个示例运行保存特征之后的读出阶段；第二个示例从保存的预测复算指标。原始输入的特征提取和原生预测器推理，请使用下面的实验指南。

运行示例测试：

```bash
# Linux / macOS
.venv/bin/python -m unittest discover -s tests -v
```

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

本地已在 Windows、Python 3.14.7 和 NumPy 2.5.3 环境中运行。仓库提供的 GitHub Actions 流程还配置了 Windows、Ubuntu 以及 Python 3.12、3.14 的检查任务。

## 实验入口

各实验模块提供相应环境与逐步运行命令。完整的特征提取和训练使用 [`env/`](../../env/README.md) 中记录的 Linux/GPU 环境。

| 实验模块 | 主要任务 | 指南 |
|---|---|---|
| 视觉属性与读出设计 | 质量、材质、特征层深度、模型规模、线性与 MLP 读出器 | [运行命令](../../code/visual_properties_layers_scale/RUN_COMMANDS.md) |
| 物理状态与动力学 | Genesis 状态、速度、运动方向与物理参数 | [运行命令](../../code/genesis_states_dynamics/RUN_COMMANDS.md) |
| 音频与触觉 | RealImpact 音频及 RCT 触觉读出 | [运行命令](../../code/audio_tactile/RUN_COMMANDS.md) |
| 事件、未来状态与深度 | IntPhys2、碰撞识别、Physion++、未来运动及原生深度 | [运行命令](../../code/events_physion_depth/RUN_COMMANDS.md) |
| 观测控制 | 时间、视角、形状和材质变化；固定与重新拟合的读出器 | [运行命令](../../code/observation_controls/RUN_COMMANDS.md) |
| 表征干预 | 池化特征删除/交换与原生 V-JEPA 2.1 干预 | [池化特征](../../code/interventions_editors/RUN_COMMANDS.md) · [原生预测器](../../code/interventions_editors/native/RUN_COMMANDS_native.md) |
| Full-PACO 补充实验 | VideoMAEv2、VideoPrism、LTX-2.5 与 MiniMax-H3 | [运行命令](../../supplement_full_paco_20261112/code/RUN_COMMANDS.md) |

## 数据与模型

代码仓库包含小型 CPU 示例。**配套实验产物 ZIP** 提供完整实验所需的已训练读出器、编辑器、预测、样本/划分清单和保留的特征记录。请按[安装说明](../../ARTIFACTS.md) 将它们放入仓库目录。

完整产物使用 `vitg` 和 `vitG` 两种不同模型路径，需要**区分大小写的 Linux 文件系统**。两个 CPU 示例可以独立运行。

对新输入进行推理或重新训练时：

1. 按对应实验指南准备数据集及划分。
2. 从官方来源获取基础模型，并采用[模型来源文档](../../MODEL_SOURCES.md) 中记录的配置。
3. 安装该实验的环境，提取特征，再运行读出器或干预命令。

原始数据媒体和第三方基础模型权重需单独获取。配套产物的公开下载托管正在准备中。已提供的权重，以及未保存的读出器或预处理组件的重建方法，见[重建说明](../../DELETED_MATERIALS_AND_REBUILD.md)。

## 仓库结构

```text
physics-probe-code/
├── examples/             # 小型 CPU 示例及其输入数据
├── code/                 # 特征提取、训练、评估与绘图
├── env/                  # 实验环境记录
├── model_loading/        # 基础模型配置与加载器
├── readouts/             # 已训练读出器与配置选择记录
├── editors/              # 表征编辑参数
├── predictions/          # 预测与保留的特征记录
├── manifests/            # 样本、划分、配对与数据生成设置
├── replay/               # 实验结果复算脚本
└── supplement_full_paco_20261112/
```

实验产物目录由配套 ZIP 填充。

## 文档

- [完整实验设置](../full_release.md)：环境、路径、数据准备与复算命令。
- [论文结果映射](../../PAPER_RESULTS_MAP.md)：论文结果及对应实验记录。
- [模型来源](../../MODEL_SOURCES.md)：基础模型配置、源码仓库、版本与使用条款。
- [运行验证结果](../../VALIDATION.md)：本地执行过的命令与数值对比。
- [重建说明](../../DELETED_MATERIALS_AND_REBUILD.md)：已删除的中间特征及未保存的组件。

## Acknowledgements

## Citation

## License
