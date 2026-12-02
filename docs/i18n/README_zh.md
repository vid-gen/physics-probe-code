<div align="center">

# What Do Foundation Models Know About Physics?

**基础模型了解多少物理？从冻结表征中读出物理量，并检验模型如何利用这些信息预测未来。**

[English](../../README.md) | 简体中文

<p>
  <a href="https://vid-gen.github.io/physics-probe/"><img src="../../assets/badges/homepage.svg" alt="项目主页"></a>
  <img src="../../assets/badges/arxiv.svg" alt="arXiv 论文">
  <a href="https://huggingface.co/datasets/Agnoto/physics-probe-artifacts"><img src="../../assets/badges/huggingface.svg" alt="下载数据和训练好的读出头"></a>
</p>

[运行 CPU 示例](#first-run) · [复现表 5 的 DINOv3](#dinov3-future) · [查找其他实验](#experiment-index)

</div>

<p align="center"><a href="../../assets/introduction.pdf"><img src="../../assets/introduction.png" width="100%" alt="论文的物理任务、模型和实验概览"></a></p>

## 获取代码

安装 [Git](https://git-scm.com/downloads) 和 [Python 3.12](https://www.python.org/downloads/)，克隆仓库。后续命令都在仓库根目录执行。

```sh
git clone https://github.com/vid-gen/physics-probe-code.git
cd physics-probe-code
```

<a id="first-run"></a>

## 运行 CPU 示例

用训练好的 V-JEPA 2.1 读出头对仓库自带的 8 个样本做预测。按使用的终端选择下面一组命令。

**Linux 或 macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python examples/native_readout.py --output-dir outputs/native
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples/native_readout.py --output-dir outputs/native
```

终端显示 **PASSED: 8 predictions** 后，打开 `outputs/native/predictions.csv`，查看四个摩擦场景和四个旋转场景的预测。要从仓库自带的测试预测复算表 19，请见[结果核对说明](../../VALIDATION.md#table-19)。

<a id="dinov3-future"></a>

## 复现表 5 中 DINOv3 的未来运动预测

表 5 的 DINOv3 ViT-L/16 行有三个 **Genesis** 指标。下面从每段视频的观测窗口提取特征，再用训练好的读出头预测未来位移、角速度和有符号累积转角。

### 1. 配置环境

这条流程使用 Python 3.12 和支持 BF16 的 NVIDIA GPU。在仓库根目录创建并激活特征提取环境。

**Linux**

```sh
python3.12 -m venv .venv-dino
source .venv-dino/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv-dino
.\.venv-dino\Scripts\Activate.ps1
```

按操作系统和显卡驱动选择对应的 CUDA 版本，安装 PyTorch 和 torchvision。以 CUDA 13.0 为例，可运行下面的命令。[PyTorch 官方安装选项](https://pytorch.org/get-started/locally/)

```sh
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
```

安装其余依赖，确认当前环境的 CUDA 和 BF16 检查均输出 `True`。

```sh
python -m pip install -r requirements-dinov3-future.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

### 2. 下载实验数据和读出头

运行以下命令下载并解压两个 ZIP，共 **488.5 MB**。Genesis 主包提供视频、目标掩码、真值和分组划分。读出头包提供三个目标在三个划分上使用的九个固定读出头。

```sh
python tools/prepare_experiment.py genesis-future --model dinov3_vitl16 --install
```

### 3. 下载 DINOv3 ViT-L/16

在[官方模型页](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)申请访问。获批后，用同一账号登录，下载模型配置和权重（约 1.21 GB）。

```sh
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m config.json model.safetensors --revision ea8dc2863c51be0a264bab82070e3e8836b02d51 --local-dir models/dinov3-vitl16
```

### 4. 运行所选目标

复现表 5 的全部三个指标，执行以下命令。

```sh
python tools/reproduce_dinov3_future.py run --weights models/dinov3-vitl16 --device cuda
```

只复现位移，执行以下命令。

```sh
python tools/reproduce_dinov3_future.py run --weights models/dinov3-vitl16 --device cuda --target displacement --output outputs/dino-displacement
```

单独复现角速度或累积转角时，将 `--target` 分别设为 `angular-velocity` 或 `rotation`，并为该目标指定输出目录。

### 5. 查看结果

三个目标的默认输出目录是 `outputs/dinov3-future/`，上面位移示例的输出目录是 `outputs/dino-displacement/`。

| 文件 | 查看内容 |
|---|---|
| `metrics.csv` | 找到每个目标的 `mean` 行，将平均测试 R² 与表 5 对照。论文中的位移为 **0.535**，角速度为 **0.058**，有符号累积转角为 **0.104**。 |
| `predictions.csv` | 按视频和测试划分查看预测值与真值。完整运行覆盖 **164 段不同视频**，共生成 **356 条逐目标、逐划分的预测**。 |
| `features/` | 保存每段视频的特征。使用默认输出目录时，运行 `python tools/reproduce_dinov3_future.py score` 即可用已有特征重新评分。 |

<a id="experiment-index"></a>

## 按论文问题查找其他实验

先用下表找到任务名。以下第一行列出 Genesis 状态实验实际提供的模型，第二行列出复现 LTX-2.5 的 IntPhys2 实验需要下载的分包。在第二行末尾加 `--install` 即可下载并解压。在线下载需要 `huggingface_hub`，可用 `python -m pip install huggingface_hub` 安装。已有 ZIP 时，用 `--archive-dir <文件夹>` 指定存放位置。

```sh
python tools/prepare_experiment.py genesis-states
python tools/prepare_experiment.py intphys2 --model ltx25_22b
```

| 我想复现什么 | 输入数据和下载任务名 | 脚本与命令 |
|---|---|---|
| 表 2 的物体质量或材质 | ABO / PACO。按论文与代码对应表定位选中的读出头。原始属性和全层实验分别选 `single-image`、`property-layers`。补充实验中，材质选 `full-paco`，LTX 表 2 的质量选 `abo-mass-unified`，其逐层质量选 `abo-mass-layers` | [视觉属性读出](../../code/visual_properties_layers_scale/RUN_COMMANDS.md) · [完整 PACO 配置](../../supplement_full_paco_20261112/code/RUN_COMMANDS.md) |
| 表 3、14 的已观测状态与物理参数，表 15 的运动方向 | Genesis，分别选 `genesis-states` 或 `genesis-direction` | [按模型提取特征和拟合读出头](../../code/genesis_states_dynamics/RUN_COMMANDS.md) |
| 表 4 的听觉或触觉 | RealImpact / RCT，`audio-touch` | [听觉与触觉流程](../../code/audio_tactile/RUN_COMMANDS.md) |
| 表 5 的事件判断、碰撞识别或未来运动 | IntPhys2 对应 `intphys2`，SSv2 对应 `collision`，Genesis 对应 `genesis-future` | [指南第 1–2 节为事件，第 3 节为未来运动](../../code/events_physion_depth/RUN_COMMANDS.md) |
| 图 5、表 19 的观测变化 | Genesis，按条件选 `temporal-controls`、`viewpoint-controls`、`shape-controls`、`material-controls` | [固定读出与重新拟合](../../code/observation_controls/RUN_COMMANDS.md) |
| 图 3–4 的层深与模型规模 | 按目标用 ABO、PACO 或 Genesis。Genesis 摩擦轨迹选 `genesis-friction-scale` | [层深与模型规模](../../code/visual_properties_layers_scale/RUN_COMMANDS.md) |
| 图 6、表 21–22 的特征删除或交换 | Genesis，按实验选 `pooled-edits`、`native-edits` 或 `native-edits-decorrelated` | [固定未来读出](../../code/interventions_editors/RUN_COMMANDS.md) · [V-JEPA 原生预测器](../../code/interventions_editors/native/RUN_COMMANDS_native.md) |
| Physion++ 质量或速率，原生视频深度 | Physion++ 选 `physion`，Bonn / TUM RGB-D 选 `native-depth` | [Physion++](../../code/events_physion_depth/RUN_COMMANDS.md) · [原生深度](../../code/events_physion_depth/depth/RUN_COMMANDS_depth.md) |

其他模型使用各自的提取脚本。先在[模型清单](../../MODEL_SOURCES.csv)查找对应配置，`official_entry` 是官方模型来源，`exact_revision` 是权重版本，`conda_env` 是提取环境。按[环境说明](../../env/README.md)安装，再打开上表最后一列，查看工作目录、提取命令、读出或训练命令以及输出位置。包含大小写不同配置名的多模型压缩包需要解压到区分大小写的 Linux 文件系统。Genesis 原始输入随数据包发布，其他基准的媒体文件从各数据集原始来源获取。

[数据包内容](../../ARTIFACTS.md) · [论文与代码对应关系](../../PAPER_RESULTS_MAP.md) · [Genesis 样本结构](../../GENESIS_DATA.md) · [需要重新拟合的组件](../../DELETED_MATERIALS_AND_REBUILD.md) · [结果核对说明](../../VALIDATION.md)

## Acknowledgements

## Citation

## License
