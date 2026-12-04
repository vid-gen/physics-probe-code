<div align="center">

# What Do Foundation Models Know About Physics?

**基础模型了解多少物理？从冻结表征中读出物理量，并检验模型如何利用这些信息预测未来。**

[English](../../README.md) | 简体中文

<p>
  <a href="https://vid-gen.github.io/physics-probe/"><img src="../../assets/badges/homepage.svg" alt="项目主页"></a>
  <img src="../../assets/badges/arxiv.svg" alt="arXiv 论文">
  <a href="https://huggingface.co/datasets/Agnoto/physics-probe-artifacts"><img src="../../assets/badges/huggingface.svg" alt="下载数据和训练好的读出头"></a>
</p>

[仓库结构](#layout) · [安装环境](#installation) · [数据与权重](#downloads) · [评估](#evaluation) · [训练](#training)

</div>

<p align="center"><a href="../../assets/introduction.pdf"><img src="../../assets/introduction.png" width="100%" alt="论文的物理任务、模型和实验概览"></a></p>

<a id="layout"></a>
<a id="experiment-index"></a>

## 仓库结构

`code/` 下的六个模块评估冻结基础模型中的物理信息。按研究问题选择模块，打开对应的运行指南，即可找到工作目录、环境、输入文件和执行命令。

```text
physics-probe-code/
├── code/
│   ├── visual_properties_layers_scale/  # 物体属性、特征层和模型规模
│   ├── genesis_states_dynamics/         # 已观测运动与物理参数
│   ├── audio_tactile/                   # 听觉与触觉
│   ├── events_physion_depth/            # 物理事件、未来运动与视频深度
│   ├── observation_controls/            # 观测条件变化下的固定读出与重新拟合
│   └── interventions_editors/           # 删除或交换冻结表征中的成分
├── paco_material_abo_mass/             # PACO 材质识别与 LTX-2.5 的 ABO 质量预测
├── examples/                            # 附带输入的 CPU 示例
├── tools/                               # 按实验选择和安装数据包
├── env/                                 # 各模型和任务的运行环境
└── replay/                              # 从实验输出重新计算指标
```

| 模块与运行指南 | 可以研究什么 | 输入 |
|---|---|---|
| [视觉属性、层深与模型规模](../../code/visual_properties_layers_scale/RUN_COMMANDS.md) | 估计质量、识别材质，比较不同特征层和模型规模的读出效果 | ABO、PACO、Genesis |
| [状态与动力学](../../code/genesis_states_dynamics/RUN_COMMANDS.md) | 从视频读出位置、速度、运动方向和仿真参数 | Genesis |
| [听觉与触觉](../../code/audio_tactile/RUN_COMMANDS.md) | 从撞击声估计距离，从声音或触觉图像识别材质 | RealImpact 音频、RCT 触觉图像 |
| [事件、未来运动与深度](../../code/events_physion_depth/RUN_COMMANDS.md) | 判断物理一致性、识别碰撞、预测未来运动、评估原生深度输出 | IntPhys2、SSv2、Physion++、Genesis、Bonn、TUM RGB-D |
| [观测条件对照](../../code/observation_controls/RUN_COMMANDS.md) | 改变时间顺序、视角、形状或材质，比较固定读出与重新拟合的结果 | Genesis 各观测对照集 |
| [表征干预](../../code/interventions_editors/RUN_COMMANDS.md) | 删除或交换特征成分，检验对固定读出头或[原生预测器](../../code/interventions_editors/native/RUN_COMMANDS_native.md)的影响 | Genesis 观测、训练好的读出头和编辑器 |

完整 PACO 配置和相关的 LTX 质量实验见[PACO 材质与 ABO 质量实验指南](../../paco_material_abo_mass/code/RUN_COMMANDS.md)。要查论文中的某项结果，可按图号或表号查看[论文与代码对应表](../../PAPER_RESULTS_MAP.md)。

<a id="installation"></a>
<a id="first-run"></a>

## 安装环境

克隆仓库，进入根目录。

```bash
git clone https://github.com/vid-gen/physics-probe-code.git
cd physics-probe-code
```

**CPU 示例。** 按使用的终端选择一组命令创建并激活 Python 3.12 环境，然后安装依赖。

**Linux 或 macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
```

**特征提取与训练。** 按骨干模型和执行阶段选择环境。多个模块可以共用同一个编码器环境。

| 阶段 | 环境 | 主要依赖 |
|---|---|---|
| 图像与几何编码器、多个任务的读出训练 | `diffusion_encoder` | Python 3.10、PyTorch、torchvision |
| 视频编码器与生成式骨干 | `vjepa_probe`、`videoprism_jax`、`cosmos_probe`、`ltx25_probe`、`wow_probe`、`v2f_diffusion` | PyTorch 或 JAX/Flax，以及模型专用库 |
| 音频与触觉编码器 | `audio_enc`、`touch_probe`、`touch_tvl`、`touch_anytouch` | PyTorch，音频使用 torchaudio，触觉依模型选用相应库 |
| Genesis 仿真与渲染 | `genesis_sim2` | Genesis、PyTorch |

例如，在 Linux 上用 Conda 创建音频环境时，执行以下命令。使用其他骨干时，先在[模型清单](../../MODEL_SOURCES.csv)查找其 `conda_env`，再按[环境说明](../../env/README.md)选择对应的 CUDA 和软件版本。

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu124 conda env create -f env/audio_enc/environment.yml
conda activate audio_enc
```

<a id="downloads"></a>

## 数据与权重

| 下载入口 | 内容 | 用途 |
|---|---|---|
| [Genesis 主数据包 · 453 MB](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/resolve/84f95c6052575059138b615a61b519210086d81b/raw-genesis-main-001.zip?download=true) | 1,332 条轨迹的视频、目标掩码、物理状态和分组划分 | Genesis 主实验 |
| [Genesis 对照数据](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/tree/main) | 视角、新形状、材质和去相关摩擦各有独立 ZIP | 对应的观测对照或干预实验 |
| [ABO 原图与原实验掩码](../../ABO_DATA.md) | 质量包 16.464 MB；材质包 25.002 MB。包含冻结的实验图片、前景掩码和样本索引 | ABO 质量与材质实验 |
| [训练好的读出头与编辑器](../../ARTIFACTS.md) | 按实验打包的任务读出头和表征编辑参数 | 评估与干预 |
| [官方骨干权重](../../MODEL_SOURCES.md) | 模型来源、权重版本、特征层和池化方式 | 特征提取 |

按模型安装时，先列出任务支持的配置，再把所需模型的 ID 传给安装脚本。以下命令以 VGGT 为例，安装 Genesis 状态与参数实验所需的输入。

```bash
python -m pip install huggingface_hub
python tools/prepare_experiment.py genesis-states
python tools/prepare_experiment.py genesis-states --model vggt_1b_frame --install
```

安装后，Genesis 样本位于 `data/genesis/`，划分文件位于 `manifests/`，训练好的读出头位于 `readouts/`。读取视频、掩码和仿真状态的方法见 [Genesis 数据结构](../../GENESIS_DATA.md)。

两个 ABO 数据包已在 [Hugging Face](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/tree/main) 发布。请按 [ABO 数据准备指南](../../ABO_DATA.md) 下载，或通过 `--archive-dir` 安装已有压缩包。质量包保留原清单全部 2,145 行，其中 96 行为 `valid=false`，特征提取沿用原来的 2,049 个有效样本。材质包包含最终 3,183 张图片及掩码，与原有 94,398 对的配对清单一致。尚未安装对应清单时，按需使用现有的 `manifests-001.zip`（45.253 MB）。其他基准按各模块的数据指南准备。

将本地 ABO ZIP 放到 `artifacts_download/`，然后运行所需任务对应的命令：

```bash
python -m pip install pandas pyarrow Pillow huggingface_hub
python tools/prepare_abo.py --task mass --archive-dir artifacts_download
python tools/prepare_abo.py --task material --archive-dir artifacts_download
```

<a id="evaluation"></a>

## 1. 评估

在 CPU 环境中，从仓库根目录运行所需示例。

```bash
python examples/native_readout.py --output-dir outputs/native
python examples/replay_observation_controls.py --output-dir outputs/observation
```

| 程序 | 输入与输出 |
|---|---|
| `native_readout.py` | 将训练好的 V-JEPA 2.1 读出头应用于仓库自带的 8 个特征向量。打开 `outputs/native/predictions.csv` 查看摩擦场景和旋转场景的预测。 |
| `replay_observation_controls.py` | 从仓库自带的逐样本预测重新计算观测对照指标。打开 `outputs/observation/comparisons.csv` 查看逐项结果，在同目录的 `summary.json` 查看汇总。 |

从原始输入开始评估时，按模块指南中记录的骨干配置提取特征，再用训练好的读出头对指定测试集评分。评估原生视频深度时，按[深度推理指南](../../code/events_physion_depth/depth/RUN_COMMANDS_depth.md)直接运行模型的深度预测头。

<a id="training"></a>

## 2. 训练读出头

冻结骨干模型，按发布的数据划分训练任务读出头。以 AudioMAE 的距离线性读出为例，先激活 `audio_enc`，完成[音频指南](../../code/audio_tactile/RUN_COMMANDS.md)中 **RealImpact 数据与音频片段的准备步骤**，设置 `OUTPUT_ROOT` 并建立音频工作目录，然后运行以下命令。

```bash
cd "$OUTPUT_ROOT/audio_encoder"
python src/ri_extract_audiomae.py --stage extract
python src/ri_distance_probe.py --stage linear --encoders audiomae --probes linear --layers 4 8 12 --out_dir outputs/ri_probe/audiomae_distance
```

特征数组保存在音频工作目录下的 `outputs/ri/`，评估分数写入 `outputs/ri_probe/audiomae_distance/results.csv`，同目录的 `splits.json` 保存各折的数据划分。视觉任务可按目标查看[物体属性训练命令](../../code/visual_properties_layers_scale/RUN_COMMANDS.md)或 [Genesis 状态与参数训练命令](../../code/genesis_states_dynamics/RUN_COMMANDS.md)。

## Acknowledgements

感谢 [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) 团队提供物理仿真平台，我们使用该平台生成了受控实验中的物体运动轨迹。感谢各研究团队公开本研究使用的模型权重、代码和数据集。本研究评测的模型及其权重来源见[模型来源清单](../../MODEL_SOURCES.md)。

## Citation

## License

[MIT](../../LICENSE)
