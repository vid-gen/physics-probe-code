"""an earlier pipeline stage: assemble the Genesis main-set temporal-control table (T4/results/genesis_temporal/).
Outputs: cells.csv, selected_layers.csv, old_vs_new.csv, anchors.csv, summary.txt (Chinese), readout_guide.txt.
Reads only result files (no features)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pfeat as PF

OUT = PF.T4 / 'results/genesis_temporal'
RES = OUT / 'per_model'
OLD_SEC5 = PF.ROOT / 'layerwise_readouts/results/cosmos_temporal/sec5/per_label_long.csv'
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
TASKS = {'mass': ['mass_log10'], 'friction': ['speed_mean', 'friction'], 'kinematics': ['vx', 'vy']}
VAR = {'mass_log10': '质量（log10 kg）', 'speed_mean': '平均速率', 'friction': '摩擦系数 μ', 'vx': '带符号速度 vx', 'vy': '带符号速度 vy'}
BATCH = {'mass': '质量批（100 条视频，25 组）', 'friction': '摩擦批（128 条，32 组）', 'kinematics': '运动批（192 条，48 组）'}
COND = {'normal': '正常序列', 'static': '重复首帧', 'terminal': '重复末帧', 'shuffle': '两帧块乱序'}
CMODE = {'normal': 'ordered', 'static': 'static', 'terminal': 'terminal', 'shuffle': 'shuffle'}
FRAMES = {'w32': '第 0–31 帧（32 帧）', 'w33': '第 0–32 帧（33 帧，结构要求 1+8k / 1+4k）'}
SEEDS = ['91801', '91802', '91803']


def jl(p):
    return json.loads(Path(p).read_text())


def cells():
    out = []
    for m in MODELS:
        for task, tg in TASKS.items():
            nd = RES / m / task / 'normal' / f'layerwise_{m}.json'
            if not nd.exists():
                continue
            JN = jl(nd)
            nl = len(JN['layer'])
            base = dict(model=m, model_name=PF.NAME[m], input_frames=FRAMES[PF.WINDOW[m]],
                        labels='labels_genesis_w32.csv' if PF.WINDOW[m] == 'w32' else 'labels_genesis_w33.csv（与以往相同）',
                        batch=task, n_videos=JN['n_videos'], n_groups=JN['n_groups'], n_positions=nl)
            for target in tg:
                for cond in COND:
                    for rd in ('mlp', 'ridge'):
                        if cond == 'normal':
                            s = JN['selected'][target][rd]
                            out.append(dict(base, target=target, variable=VAR[target], condition=cond, condition_name=COND[cond],
                                            head='normal', readout=rd, layer=s['common_layer'], layer_idx0=s['common_idx'],
                                            rel_depth=round(s['common_rel_depth'], 4), val_r2_mean3=s['common_val_r2'],
                                            test_r2_mean3=s['common_test_r2'], **{f'test_r2_{k}': v for k, v in zip(SEEDS, s['common_test_r2_per_seed'])},
                                            per_seed_layers=';'.join(map(str, s['per_seed_layers'])),
                                            per_seed_sel_test_r2_mean3=s['per_seed_mean3_test_r2']))
                            continue
                        jr = RES / m / task / cond / f'layerwise_{m}.json'
                        if jr.exists():
                            s = jl(jr)['selected'][target][rd]
                            out.append(dict(base, target=target, variable=VAR[target], condition=cond, condition_name=COND[cond],
                                            head='refit', readout=rd, layer=s['common_layer'], layer_idx0=s['common_idx'],
                                            rel_depth=round(s['common_rel_depth'], 4), val_r2_mean3=s['common_val_r2'],
                                            test_r2_mean3=s['common_test_r2'], **{f'test_r2_{k}': v for k, v in zip(SEEDS, s['common_test_r2_per_seed'])},
                                            per_seed_layers=';'.join(map(str, s['per_seed_layers'])),
                                            per_seed_sel_test_r2_mean3=s['per_seed_mean3_test_r2']))
                        fj = RES / m / task / 'fixed.json'
                        if fj.exists():
                            for c in jl(fj)['cells']:
                                if c['cond'] == cond and c['target'] == target and c['readout'] == rd:
                                    out.append(dict(base, target=target, variable=VAR[target], condition=cond, condition_name=COND[cond],
                                                    head='fixed', readout=rd, layer=c['layer'], layer_idx0=c['idx'],
                                                    rel_depth=round(c['layer'] / PF.NBLOCKS[m], 4), val_r2_mean3='',
                                                    test_r2_mean3=c['test_r2_mean3'],
                                                    **{f'test_r2_{k}': v for k, v in zip(SEEDS, c['test_r2_per_seed'])},
                                                    per_seed_layers=';'.join(map(str, c['per_seed_layers'])),
                                                    per_seed_sel_test_r2_mean3=c['per_seed_sel_test_r2_mean3']))
    return out


def old_table():
    o = {}
    with OLD_SEC5.open() as f:
        for r in csv.DictReader(f):
            o[(r['model'], r['mode'], r['task'], r['target'])] = r
    return o


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(v):
    return '   —  ' if v is None or v == '' else f'{float(v):7.3f}'


def main():
    C = cells()
    write_csv(OUT / 'cells.csv', C)
    write_csv(OUT / 'selected_layers.csv', [dict(model=c['model'], batch=c['batch'], target=c['target'], condition=c['condition'],
                                                 head=c['head'], readout=c['readout'], layer_1based=c['layer'],
                                                 layer_index_0based=c['layer_idx0'], n_positions=c['n_positions'],
                                                 per_seed_layers_1based=c['per_seed_layers']) for c in C])
    idx = {(c['model'], c['batch'], c['target'], c['condition'], c['head'], c['readout']): c for c in C}
    OLD = old_table()
    ON = []
    for m in MODELS:
        for task, tg in TASKS.items():
            for target in tg:
                for cond in COND:
                    for head in (('normal',) if cond == 'normal' else ('fixed', 'refit')):
                        o = OLD.get((m, 'static' if cond == 'normal' else CMODE[cond], task, target))
                        oldv = None
                        if o:
                            oldv = float(o['normal_r2'] if head == 'normal' else o[f'{head}_r2'])
                        nr = idx.get((m, task, target, cond, head, 'ridge'))
                        nm = idx.get((m, task, target, cond, head, 'mlp'))
                        ON.append(dict(model=m, model_name=PF.NAME[m], batch=task, target=target, condition=cond, head=head,
                                       old_ridge_superseded=oldv,
                                       old_protocol='已被取代：岭回归，各划分各自在验证集上选层；候选位置 ' +
                                                    ('DINOv3-L 4 个（第 6/12/18/24 层）' if m == 'dinov3_vitl16' else
                                                     'VGGT-1B 5 个（enc 与第 6/12/18/24 层）' if m == 'vggt_1b' else '全部层') +
                                                    '；以往窗口（33 帧前缀）与以往标签',
                                       new_ridge_common_layer=nr['test_r2_mean3'] if nr else None, new_ridge_layer=nr['layer'] if nr else None,
                                       new_ridge_per_seed_sel=nr['per_seed_sel_test_r2_mean3'] if nr else None,
                                       new_mlp_common_layer=nm['test_r2_mean3'] if nm else None, new_mlp_layer=nm['layer'] if nm else None))
    write_csv(OUT / 'old_vs_new.csv', ON)
    AN = []
    for m in MODELS:
        p = RES / m / 'anchor_old' / 'anchor_check.json'
        if p.exists():
            a = jl(p)
            AN.append(dict(model=m, anchor_ok=a['anchor_ok'], ridge_normal_max_abs_diff=a['ridge_normal_max_abs_diff'],
                           temporal_cells=a['temporal_cells_compared'], temporal_out_of_tol=len(a['temporal_cells_out_of_tol']),
                           temporal_max_abs_diff_fixed=max((abs(r['fixed_diff']) for r in a['temporal'] if 'fixed_diff' in r), default=None),
                           temporal_max_abs_diff_refit=max((abs(r['refit_diff']) for r in a['temporal'] if 'refit_diff' in r), default=None),
                           mlp_median_abs_diff_max=a['mlp_median_abs_diff_max']))
    write_csv(OUT / 'anchors.csv', AN)
    L = []
    A = L.append
    A('Genesis 主集：时序控制 × Fixed/Refit × MLP/岭回归（全部层、验证集选层）—— 本轮重算结果（2026-11-08）')
    A('')
    A('一、做了什么')
    A('  六个模型：DINOv3-L、V-JEPA2.1-L、Qwen3-VL-8B 视觉塔（merger 之前）、LTX-2.5、VGGT-1B、Cosmos-Predict2.5-2B 后训练版。')
    A('  三个批次与变量：质量批（100 条视频、25 组）读质量（log10 kg）；摩擦批（128 条、32 组）读同一场景的平均速率和摩擦系数 μ；')
    A('    运动批（192 条、48 组）读带符号速度 vx、vy。每个批次 3 种固定划分（种子 91801/91802/91803，按组划分训练/验证/测试 = 一半/四分之一/四分之一），')
    A('    指标是测试集 R²，3 个划分取平均。')
    A('  四种输入：正常序列；重复首帧（第一帧重复填满输入）；重复末帧（窗口最后一帧重复填满）；两帧块乱序（相邻两帧一组共 16 组，按以往固定置换')
    A('    default_rng(92321).permutation(16) 打乱组的顺序，组内两帧顺序不变）。')
    A('  读出：Refit = 在该输入条件的训练集上重新训练读出头（层、超参数在该条件的验证集上选）；Fixed = 在正常序列上训练好的读出头原样使用')
    A('    （包括它在正常序列验证集上选出的层）。每种都做 MLP（16→128→1，权重衰减和训练轮数在验证集上逐层选）和岭回归（标准化→PCA16→岭回归，α 在验证集上逐层选）。')
    A('  选层：每个模型的全部层都参与；每个"模型 × 变量 × 条件 × 读出器"选一个公共层 = 3 个划分验证集 R² 平均最高的层，报告该层 3 个划分的测试 R² 平均。')
    A('    测试集不参与任何选择。另给出"每个划分各自选层"的数值（cells.csv 的 per_seed_* 列）。')
    A('  层号：从 1 开始（第 i 个 transformer block 记作 i）；VGGT-1B 的第 0 层是图像块编码器（DINOv2）的输出 enc，第 1–24 层是聚合器的 24 个 block-pair。')
    A('    selected_layers.csv 里同时给出从 0 开始的位置序号（layer_index_0based）。LTX-2.5、Cosmos 只用以往选定的噪声档 σ*（t671）的全部层。')
    A('')
    A('二、输入帧与标签')
    A('  核查结果：以往各轮 Genesis 主集的可见前缀是 33 帧（第 0–32 帧，观察末端 = 第 32 帧；重力批 17 帧）。32 帧输入的模型（DINOv3-L、V-JEPA2.1-L、')
    A('    Qwen3-VL-8B、VGGT-1B）以往实际输入的是从 33 帧里按 rint(linspace(0,32,32)) 取的 32 帧，即第 0–15、17–32 帧（跳过第 16 帧）；')
    A('    LTX-2.5（要求 1+8k 帧）和 Cosmos（要求 1+4k 帧）输入完整的第 0–32 帧。')
    A('  本轮：32 帧模型统一输入第 0–31 帧；LTX-2.5 和 Cosmos 结构上必须 33 帧，输入第 0–32 帧（与以往相同）。')
    A('  标签：32 帧模型用按新窗口（观察末端 = 第 31 帧）从仿真状态文件 states.npz 重算的标签 labels_genesis_w32.csv；LTX-2.5、Cosmos 的窗口没变，')
    A('    用以往标签（labels_genesis_w33.csv，与以往逐位相同）。质量、μ 与窗口无关不变；vx、vy 是观察段平均速度，运动批是匀速运动，变化 <1e-7；')
    A('    平均速率（观察段 |v| 的平均）在摩擦批里变化最大差 0.049 m/s（标准差 0.51，新旧相关 0.99995）。完整差异表：labels/w32_vs_previous_labels.txt。')
    A('  两帧块乱序在 33 帧模型上沿用以往规则（33 帧里第 16 帧留在原位，其余帧按同一置换以两帧块打乱）。')
    A('  逐帧模型（DINOv3-L、VGGT-1B）每帧单独编码，时间池化是各帧特征的平均，所以两帧块乱序的输入特征与正常序列逐位相同：它们的乱序 Fixed/Refit 就等于正常值，')
    A('    这是结构性结果，不是读出头的性质。')
    A('')
    A('三、主表（测试 R²，3 个划分平均；括号里是选中的层号，从 1 开始）')
    for task, tg in TASKS.items():
        A(f'  {BATCH[task]}')
        for target in tg:
            A(f'    变量：{VAR[target]}')
            A('      模型                         读出   正常          重复首帧 Fixed / Refit        重复末帧 Fixed / Refit        两帧块乱序 Fixed / Refit')
            for m in MODELS:
                for rd in ('mlp', 'ridge'):
                    def g(cond, head):
                        c = idx.get((m, task, target, cond, head, rd))
                        return f"{c['test_r2_mean3']:7.3f}({c['layer']:>2})" if c else '     —    '
                    A(f"      {PF.NAME[m]:28s} {('MLP' if rd == 'mlp' else '岭回归'):5s} {g('normal', 'normal')}   "
                      f"{g('static', 'fixed')} / {g('static', 'refit')}   {g('terminal', 'fixed')} / {g('terminal', 'refit')}   "
                      f"{g('shuffle', 'fixed')} / {g('shuffle', 'refit')}")
        A('')
    A('四、新旧口径对照（以往数字已被取代）')
    A('  以往口径：只有岭回归；每个划分各自在验证集上选层；DINOv3-L 只在第 6/12/18/24 层、VGGT-1B 只在 enc 与第 6/12/18/24 层里选，其余四个模型')
    A('    以往已经是全部层（LTX-2.5、Cosmos 在 σ* 的全部层）；以往窗口和标签。新口径见第一节。完整对照：old_vs_new.csv。')
    A('  下表列：以往岭回归〔已被取代〕 / 本轮岭回归（公共层） / 本轮岭回归（各划分各自选层，最接近以往口径） / 本轮 MLP（公共层）')
    for r in ON:
        A(f"    {PF.NAME[r['model']]:28s} {r['batch']:10s} {VAR[r['target']]:12s} {COND[r['condition']]:6s} {r['head']:6s} "
          f"{fmt(r['old_ridge_superseded'])}〔已被取代〕 {fmt(r['new_ridge_common_layer'])} {fmt(r['new_ridge_per_seed_sel'])} {fmt(r['new_mlp_common_layer'])}")
    A('')
    A('五、锚点（先用以往窗口、以往标签、以往候选位置复现以往数字，再切换新窗口）')
    for a in AN:
        A(f"  {PF.NAME[a['model']]:28s} 通过={a['anchor_ok']}；正常序列岭回归逐划分最大差 {a['ridge_normal_max_abs_diff']:.4f}；时序控制 {a['temporal_cells']} 格，"
          f"Fixed 最大差 {a['temporal_max_abs_diff_fixed']:.4f}、Refit 最大差 {a['temporal_max_abs_diff_refit']:.4f}；"
          f"MLP 全部层逐层差的中位数最大 {a['mlp_median_abs_diff_max'] if a['mlp_median_abs_diff_max'] is not None else float('nan'):.4f}")
    A('  比较对象：正常序列 = 上一轮 Genesis 主集岭回归（逐划分选中层的测试 R² 与预测值）；时序控制 = 上一轮时序控制统一重算表的逐变量数值（3 划分平均）；')
    A('    MLP = 上一轮逐层实验（摩擦批、运动批，全部层，划分 91801）的逐层测试 R²。DINOv3-L、VGGT-1B 以往存的是 fp16 的时间平均特征，本轮由逐帧 fp32')
    A('    特征现算平均，差异在千分位以内。详细数字：per_model/<模型>/anchor_old/anchor_check.json，汇总 anchors.csv。')
    A('')
    A('六、文件')
    A('  cells.csv：每格一行（模型、输入帧、标签文件、批次、变量、条件、Fixed/Refit/正常、读出器、选中层（从 1 开始）、位置序号（从 0 开始）、')
    A('    3 个划分的测试 R² 及平均、各划分各自选层的层号和平均）。selected_layers.csv：每格选中的层号。old_vs_new.csv：新旧口径对照。anchors.csv：锚点。')
    A('  per_model/<模型>/<批次>/<normal|static|terminal|shuffle>/：layerwise_<模型>.json（每层验证/测试 R²、超参数、选层）、heads/（读出头）。')
    A('  per_model/<模型>/<批次>/fixed.json：Fixed 各格及逐层曲线；fixed_pred_*.npz：Fixed 的逐视频预测。')
    A('  正常序列的读出头（Fixed 用，新形状实验也用它）：per_model/<模型>/<批次>/normal/heads/，说明见 readout_guide.txt。')
    A('  标签：labels/labels_genesis_w32.csv、labels_genesis_w33.csv、w32_vs_previous_labels.txt。')
    (OUT / 'summary.txt').write_text('\n'.join(L) + '\n')
    (OUT / 'readout_guide.txt').write_text(
        '正常序列读出头（Genesis 主集，本轮窗口）\n'
        '位置：per_model/<模型>/<mass|friction|kinematics>/normal/heads/\n'
        '  ridge/<批次>_<划分种子>_pca16_ordered_target/layer_preprocessing.npz：每层的标准化均值 pp_mean (L,D)、尺度 pp_scale (L,D)、PCA 主成分 components (L,16,D)\n'
        '        （训练+验证集上拟合）；<变量>/layer_heads.npz：每层岭回归 alpha、mean、weight、intercept；\n'
        '        预测 = (((x - pp_mean)/pp_scale) @ components.T - mean) @ weight + intercept\n'
        '  mlp/<批次>_<划分种子>/layer_preprocessing.npz：每层 PCA16 预处理；<变量>/layer_heads_mlp.npz：每层 MLP 参数（0.weight/0.bias/2.weight/2.bias，\n'
        '        label_mean、label_scale、wd、epochs）；预测 = MLP(z) * label_scale + label_mean（float32 网络）。\n'
        '  层：数组按特征轴顺序堆叠（位置序号从 0 开始）；layer 字段是层号（从 1 开始，VGGT 的 0 = enc）。Fixed 用的层 = layerwise_<模型>.json 中\n'
        '        selected[<变量>][mlp|ridge].common_idx（正常序列验证集选出）。\n'
        '  特征：目标掩码池化（ordered_target 键），32 帧模型输入第 0–31 帧，LTX-2.5/Cosmos 输入第 0–32 帧（σ* = t671）。\n'
        '  应用示例：P/readout/genesis_tc.py 的 apply_heads()。\n')
    print('wrote', OUT / 'summary.txt', len(C), 'cells')


if __name__ == '__main__':
    main()
