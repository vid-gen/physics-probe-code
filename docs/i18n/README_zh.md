<div align="center">

# What Do Foundation Models Know About Physics?

**基础模型了解多少物理？从冻结表征中读出物理量，并检验模型如何利用这些信息预测未来。**

[English](../../README.md) | 简体中文

<p>
  <img src="../../assets/badges/homepage.svg" alt="项目主页（待发布）">
  <img src="../../assets/badges/arxiv.svg" alt="arXiv（待发布）">
  <a href="https://huggingface.co/datasets/Agnoto/physics-probe-artifacts"><img src="../../assets/badges/huggingface.svg" alt="下载数据和训练好的读出头"></a>
</p>

[第一次运行](#first-run) · [复现表 5 的 DINOv3](#dinov3-future) · [查找其他实验](#experiment-index)

</div>

<p align="center"><a href="../../assets/introduction.pdf"><img src="../../assets/introduction.png" width="100%" alt="论文的物理任务、模型和实验概览"></a></p>

在普通电脑上体验代码，可以先跑 CPU 示例。要复现论文里的结果，先选**表中的目标列和模型配置**。以表 5 的 DINOv3 为例，同一行里有 IntPhys2 事件判断、SSv2 碰撞识别和 Genesis 未来运动。下面的完整示例从视频开始复现其中的三个 Genesis 指标。

<a id="first-run"></a>

## 第一次运行

在新电脑上安装 [Git](https://git-scm.com/downloads) 和 [Python 3.12](https://www.python.org/downloads/)。在准备存放项目的位置打开终端，依次执行下面两行。后续命令都从仓库根目录运行。

```sh
git clone https://github.com/vid-gen/physics-probe-code.git
cd physics-probe-code
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples/native_readout.py --output-dir outputs/native
```

**Linux 或 macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python examples/native_readout.py --output-dir outputs/native
```

终端显示 **PASSED: 8 predictions** 即表示示例通过。打开 `outputs/native/predictions.csv`，能看到四个摩擦场景和四个旋转场景的预测。这个例子使用仓库自带的 V-JEPA 2.1 预测 token 特征，实际执行训练好的读出头。

要用 CPU 核对一张完整的论文表格，可以用同一个 Python 解释器运行 `examples/replay_observation_controls.py --output-dir outputs/observation`。程序从附带的逐样本预测重新计算指标。打开 `outputs/observation/summary.json` 查看表 19 的 648 项匹配结果，逐项明细在同目录的 `comparisons.csv`。图 5 有三处已记录的末位舍入差异。

<a id="dinov3-future"></a>

## 完整示例 · 表 5 的 DINOv3 未来运动预测

**要复现的问题。** 只给定 Genesis 视频的观测片段，从 DINOv3 ViT-L/16 特征能多准确地预测未来位移、角速度和有符号累积转角？这个流程从原始视频提取 DINOv3 特征，对三个目标分别应用三个分组划分的固定读出头，最后计算各测试集上的 R²。

**1. 建立 GPU 环境。** 在仓库根目录操作。下面使用 Python 3.12 和支持 BF16 的 NVIDIA 显卡。Windows 用户运行第一组命令，Linux 用户运行第二组。

```powershell
py -3.12 -m venv .venv-dino
.\.venv-dino\Scripts\Activate.ps1
```

```sh
python3.12 -m venv .venv-dino
source .venv-dino/bin/activate
```

在刚激活的环境中运行下面三行。CUDA 13.0 这组安装命令已在 RTX 5090 上验证。如果你的显卡驱动需要其他 CUDA 版本，可在 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择对应的 torch 和 torchvision。

```sh
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-dinov3-future.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

使用 GPU 时，两项都应输出 `True`。若 PowerShell 限制激活脚本，后续命令中的 `python` 和 `hf` 可分别写成 `.\.venv-dino\Scripts\python.exe` 和 `.\.venv-dino\Scripts\hf.exe`。

**2. 安装这项实验的数据。** 以下命令下载并解压两个 ZIP，共 **488.5 MB**。Genesis 主包里有视频、目标掩码、真值和测试划分，干预实验读出头包里有该实验共用的固定未来读出头。去掉 `--install` 可以先看文件名和体积。

```sh
python tools/prepare_experiment.py genesis-future --model dinov3_vitl16 --install
```

**3. 下载冻结的 DINOv3 骨干。** 在 [DINOv3 ViT-L/16 官方模型页](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)申请访问。获批后用同一账号登录，下载配置与权重，约 1.21 GB。命令使用模型清单中登记的等价权重版本。

```sh
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m config.json model.safetensors --revision ea8dc2863c51be0a264bab82070e3e8836b02d51 --local-dir models/dinov3-vitl16
```

**4. 运行并核对结果。** 三个目标在三个划分的测试集里合计涉及 164 段不同视频。中断后重新运行相同命令，可以复用已经提取的片段。

```sh
python tools/reproduce_dinov3_future.py run --weights models/dinov3-vitl16 --device cuda
```

| 在 `outputs/dinov3-future/` 打开 | 能看到什么 |
|---|---|
| `metrics.csv` | 每个目标有三个划分的测试 R² 和一行 `mean`。论文表 5 的三项目标均值按位移、角速度、累积转角依次为 **0.535、0.058、0.104**。 |
| `predictions.csv` | 每一行对应一个目标、一个测试划分和一段视频，包含真值与预测值。同一视频进入两个测试划分时会分别列出。 |
| `features/` | 每段视频一个 DINOv3 特征文件。特征提取完成后，运行 `python tools/reproduce_dinov3_future.py score` 即可用 CPU 重新计算读出预测和指标。 |

这套流程在 Windows、RTX 5090 上从头提取特征，生成 **356 条测试预测**。位移、角速度和累积转角的平均测试 R² 分别为 **0.534221、0.059733、0.105285**。原实验未舍入的对应均值为 **0.534700、0.058499、0.104060**，两次计算最大绝对差约为 **0.00124**。

想先检查数据和模型是否能配合运行，可执行 `python tools/reproduce_dinov3_future.py extract --weights models/dinov3-vitl16 --device cuda --limit 1`。只关心位移，可在完整运行命令末尾加上 `--target displacement --output outputs/dino-displacement`，只提取位移任务的 44 个测试片段。三个目标名分别为 `displacement`、`angular-velocity` 和 `rotation`。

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

[数据包内容](../../ARTIFACTS.md) · [论文与代码对应关系](../../PAPER_RESULTS_MAP.md) · [Genesis 样本结构](../../GENESIS_DATA.md) · [需要重新拟合的组件](../../DELETED_MATERIALS_AND_REBUILD.md) · [验证记录](../../VALIDATION.md)

## Acknowledgements

## Citation

## License
