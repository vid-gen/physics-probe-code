"""an earlier pipeline stage: assemble the Genesis reverse-playback / new-camera table (T5/results/genesis_reverse_viewpoint/) and the Genesis part of
the merged big table. Reads result files only (no features).
Outputs: cells.csv, selected_layers.csv, anchors.csv, old_vs_new.csv, feature_diff_reverse.csv, camera_check (already written),
         merged_table_genesis.csv / merged_table_genesis.md, summary.txt (Chinese, no task codes)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vfeat as VF

OUT = VF.T5 / 'results/genesis_reverse_viewpoint'
RES = OUT / 'per_model'
T4R = VF.T4 / 'results'
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
TASKS = {'mass': ['mass_log10'], 'friction': ['speed_mean', 'friction'], 'kinematics': ['vx', 'vy']}
T_OF = {t: k for k, v in TASKS.items() for t in v}
VAR = {'mass_log10': '质量（log10 kg）', 'speed_mean': '平均速率', 'friction': '摩擦系数 μ', 'vx': '带符号速度 vx', 'vy': '带符号速度 vy'}
COND = {'reverse': '倒放', 'yaw35': '新机位 yaw35（水平转 35°）', 'elev15': '新机位 elev15（仰角 +15°）'}
FRAMES = {('w32', 'reverse'): '第 31,30,…,0 帧（32 帧，倒序）', ('w33', 'reverse'): '第 32,31,…,0 帧（33 帧，倒序）',
          ('w32', 'cam'): '第 0–31 帧（32 帧）', ('w33', 'cam'): '第 0–32 帧（33 帧，结构要求 1+8k / 1+4k）'}
LABELS = {'w32': 'labels_genesis_w32.csv（夜间一轮，按 32 帧窗口重算）', 'w33': 'labels_genesis_w33.csv（= 以往标签）'}
SEEDS = ['91801', '91802', '91803']
SRC_NIGHT = '夜间一轮（paper_runs_20261108_night）'
SRC_NOW = '本轮（paper_runs_20261108b_reverse_view）'
OLD_REV = VF.ROOT / 'paper_runs_20261107_fill/results/cosmos_temporal/sec5/per_label_long.csv'
OLD_CAM = VF.ROOT / 'paper_runs_20261105/results/P2-1'


def jl(p):
    return json.loads(Path(p).read_text())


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


def night_cells():
    with (T4R / 'genesis_temporal/cells.csv').open() as f:
        return list(csv.DictReader(f))


def cells():
    out = []
    for m in MODELS:
        win = VF.WINDOW[m]
        for task, tg in TASKS.items():
            fj = RES / m / task / 'fixed.json'
            FX = jl(fj)['cells'] if fj.exists() else []
            for target in tg:
                for cond in COND:
                    jr = RES / m / task / cond / f'layerwise_{m}.json'
                    JR = jl(jr) if jr.exists() else None
                    base = dict(model=m, model_name=VF.NAME[m], input_frames=FRAMES[(win, 'reverse' if cond == 'reverse' else 'cam')],
                                labels=LABELS[win], batch=task, n_videos={'mass': 100, 'friction': 128, 'kinematics': 192}[task],
                                n_groups={'mass': 25, 'friction': 32, 'kinematics': 48}[task], target=target, variable=VAR[target],
                                condition=cond, condition_name=COND[cond])
                    for rd in ('mlp', 'ridge'):
                        for c in FX:
                            if c['cond'] == cond and c['target'] == target and c['readout'] == rd:
                                out.append(dict(base, head='fixed', readout=rd, layer=c['layer'], layer_idx0=c['idx'],
                                                rel_depth=round(c['layer'] / VF.NBLOCKS[m], 4), val_r2_mean3='',
                                                test_r2_mean3=c['test_r2_mean3'], **{f'test_r2_{k}': v for k, v in zip(SEEDS, c['test_r2_per_seed'])},
                                                per_seed_layers=';'.join(map(str, c['per_seed_layers'])),
                                                per_seed_sel_test_r2_mean3=c['per_seed_sel_test_r2_mean3'],
                                                normal_test_r2_mean3=c['normal_test_r2_mean3'], source=SRC_NOW))
                        if JR is not None:
                            s = JR['selected'][target][rd]
                            out.append(dict(base, head='refit', readout=rd, layer=s['common_layer'], layer_idx0=s['common_idx'],
                                            rel_depth=round(s['common_rel_depth'], 4), val_r2_mean3=s['common_val_r2'],
                                            test_r2_mean3=s['common_test_r2'], **{f'test_r2_{k}': v for k, v in zip(SEEDS, s['common_test_r2_per_seed'])},
                                            per_seed_layers=';'.join(map(str, s['per_seed_layers'])),
                                            per_seed_sel_test_r2_mean3=s['per_seed_mean3_test_r2'], normal_test_r2_mean3='', source=SRC_NOW))
    return out


def anchors():
    rows = []
    for m in MODELS:
        p = RES / m / 'anchor/anchor_check.json'
        if not p.exists():
            rows.append(dict(model=m, model_name=VF.NAME[m], check='(未完成)', anchor_ok=''))
            continue
        a = jl(p)
        for e in a['fixed_heads']:
            rows.append(dict(model=m, model_name=VF.NAME[m], check='夜间读出头 → 本轮重提的正常特征', batch=e['task'], target=e['target'],
                             readout=e['readout'], layer=e['layer'], night=e['night'], now=e['now'], diff=e['diff'],
                             per_seed_or_per_layer_max_abs_diff=e['per_seed_max_abs_diff'], tolerance=a['tolerance'], anchor_ok=a['anchor_ok']))
        for e in a['refit']:
            rows.append(dict(model=m, model_name=VF.NAME[m], check='在重提的正常特征上重训（全部层、验证集选层）', batch=e['task'],
                             target=e['target'], readout=e['readout'], layer=f"{e['layer_night']}→{e['layer_now']}", night=e['night'],
                             now=e['now'], diff=e['diff'], per_seed_or_per_layer_max_abs_diff=e['per_layer_max_abs_diff'],
                             tolerance=a['tolerance'], anchor_ok=a['anchor_ok']))
    return rows


def old_vs_new(C, NC):
    idx = {(c['model'], c['target'], c['condition'], c['head'], c['readout']): c for c in C}
    nidx = {(c['model'], c['target'], c['readout']): c for c in NC if c['condition'] == 'normal'}
    old = {}
    with OLD_REV.open() as f:
        for r in csv.DictReader(f):
            if r['mode'] == 'reverse':
                old[(r['model'], r['task'], r['target'])] = r
    rows = []
    for m in MODELS:
        for target in VAR:
            task = T_OF[target]
            o = old.get((m, task, target))
            g = lambda h, rd, cond='reverse': (idx.get((m, target, cond, h, rd)) or {}).get('test_r2_mean3', '')
            rows.append(dict(condition='倒放', model=m, model_name=VF.NAME[m], variable=VAR[target],
                             old_source='2026-11-07 时序控制统一重算表（以往窗口、只有岭回归、各划分各自选层）〔已被取代〕',
                             old_normal_ridge=o and o['normal_r2'], old_fixed_ridge=o and o['fixed_r2'],
                             old_calibrated_ridge=o and o['calibrated_r2'], old_refit_ridge=o and o['refit_r2'],
                             new_normal_ridge=nidx[(m, target, 'ridge')]['test_r2_mean3'], new_fixed_ridge=g('fixed', 'ridge'),
                             new_refit_ridge=g('refit', 'ridge'), new_normal_mlp=nidx[(m, target, 'mlp')]['test_r2_mean3'],
                             new_fixed_mlp=g('fixed', 'mlp'), new_refit_mlp=g('refit', 'mlp'),
                             note='旧口径：以往窗口 rint(linspace(0,32,32))、以往候选层/全部层、各划分各自选层、只有岭回归；另有"校准"列（本轮不做）'))
    for m in MODELS:
        for view in ('yaw35', 'elev15'):
            for target in VAR:
                task = T_OF[target]
                vals = {}
                for s in SEEDS:
                    p = OLD_CAM / m / 'camera' / view / 'eval' / f'{task}_{s}_ordered' / target / 'summary.json'
                    if p.exists():
                        mt = jl(p)['metrics']
                        for k in ('original', 'fixed', 'calibrated', 'retrained'):
                            vals.setdefault(k, []).append(mt[k]['r2'])
                ok = all(len(vals.get(k, [])) == 3 for k in ('original', 'fixed', 'calibrated', 'retrained'))
                g = lambda h, rd: (idx.get((m, target, view, h, rd)) or {}).get('test_r2_mean3', '')
                rows.append(dict(condition=view, model=m, model_name=VF.NAME[m], variable=VAR[target],
                                 old_source=('2026-11-05 首轮视角迁移逐标签结果（以往窗口、只有岭回归、旧候选层）〔旧口径〕' if ok else
                                             '首轮视角迁移没有该模型的逐标签结果（只有 40 项平均，见视频编码器总表第三节），不逐格对照'),
                                 old_normal_ridge=float(np.mean(vals['original'])) if ok else '',
                                 old_fixed_ridge=float(np.mean(vals['fixed'])) if ok else '',
                                 old_calibrated_ridge=float(np.mean(vals['calibrated'])) if ok else '',
                                 old_refit_ridge=float(np.mean(vals['retrained'])) if ok else '',
                                 new_normal_ridge=nidx[(m, target, 'ridge')]['test_r2_mean3'], new_fixed_ridge=g('fixed', 'ridge'),
                                 new_refit_ridge=g('refit', 'ridge'), new_normal_mlp=nidx[(m, target, 'mlp')]['test_r2_mean3'],
                                 new_fixed_mlp=g('fixed', 'mlp'), new_refit_mlp=g('refit', 'mlp'),
                                 note='旧口径与本轮不同（窗口、选层、读出器），只并列、不直接相减'))
    return rows


def feature_diffs():
    rows = []
    for m in MODELS:
        for task in TASKS:
            p = RES / m / task / 'reverse' / 'feature_diff.json'
            if p.exists():
                d = jl(p)
                rows.append(dict(model=m, model_name=VF.NAME[m], batch=task, n_videos=d['n'], exactly_equal=d['exactly_equal'],
                                 max_abs=d['max_abs'], max_abs_rel=d['max_abs_rel'], rel_norm_median=d['rel_norm_median'],
                                 rel_norm_max=d['rel_norm_max']))
        for p in sorted((VF.FE / 'orig/perframe' / f'{m}_frame').glob('reverse_check_*.json')) if VF.KIND[m] == 'frame' else []:
            for e in jl(p):
                rows.append(dict(model=m, model_name=VF.NAME[m], batch='encoder_check', n_videos=1, episode_id=e['episode_id'],
                                 per_frame_max_abs=e['per_frame_max_abs'], max_abs=e['time_mean_max_abs'], max_abs_rel=e['time_mean_max_rel']))
    return rows


def merged(C, NC):
    """long + wide merged table: night (normal, static, terminal, shuffle, box, cylinder) + this round (reverse, yaw35, elev15)."""
    L = []
    for c in NC:
        L.append(dict(model=c['model'], model_name=c['model_name'], variable=c['variable'], target=c['target'], readout=c['readout'],
                      condition={'normal': '正常序列', 'static': '重复首帧', 'terminal': '重复末帧', 'shuffle': '两帧块乱序'}[c['condition']],
                      head={'normal': '正常', 'fixed': 'Fixed', 'refit': 'Refit'}[c['head']], test_r2_mean3=c['test_r2_mean3'],
                      layer=c['layer'], source=SRC_NIGHT + ' 时序大表'))
    with (T4R / 'genesis_new_shapes/cells.csv').open() as f:
        for r in csv.DictReader(f):
            for sh, nm in (('box', '新形状·方块'), ('cylinder', '新形状·圆柱')):
                for h in ('fixed', 'refit'):
                    L.append(dict(model=r['model'], model_name=r['model_name'], variable=r['target_name'], target=r['target'],
                                  readout=r['readout'], condition=nm, head=h.capitalize(), test_r2_mean3=r[f'{sh}_{h}'],
                                  layer=r[f'{sh}_{h}_layer'], source=SRC_NIGHT + ' 新形状表'))
    for c in C:
        L.append(dict(model=c['model'], model_name=c['model_name'], variable=c['variable'], target=c['target'], readout=c['readout'],
                      condition={'reverse': '倒放', 'yaw35': '新机位 yaw35', 'elev15': '新机位 elev15'}[c['condition']],
                      head=c['head'].capitalize(), test_r2_mean3=c['test_r2_mean3'], layer=c['layer'], source=SRC_NOW))
    write_csv(OUT / 'merged_table_genesis.csv', L)
    cols = [('正常序列', '正常')] + [(c, h) for c in ('重复首帧', '重复末帧', '两帧块乱序', '新形状·方块', '新形状·圆柱', '倒放',
                                                     '新机位 yaw35', '新机位 elev15') for h in ('Fixed', 'Refit')]
    ix = {(r['model'], r['target'], r['readout'], r['condition'], r['head']): r for r in L}
    md = ['# Genesis 合并大表（测试 R²，3 个按组划分平均）', '',
          '来源：正常序列、重复首帧、重复末帧、两帧块乱序 = 夜间一轮时序大表；新形状·方块 / 圆柱 = 夜间一轮新形状表；'
          '倒放、新机位 yaw35、新机位 elev15 = 本轮。正常列与夜间大表是同一批读出头、同一个公共层（本轮锚点已逐位复现）。',
          'DINOv3-L、V-JEPA 2.1-L、Qwen3-VL-8B 视觉塔、VGGT-1B 输入第 0–31 帧；LTX-2.5、Cosmos 结构上必须 33 帧，输入第 0–32 帧；倒放时 32 帧模型输入第 31..0 帧，LTX-2.5、Cosmos 输入第 32..0 帧。',
          'Fixed = 夜间一轮在正常序列、原机位上训练的读出头和它选出的公共层原样使用；Refit = 在该条件上重训读出头并在全部层里按验证集重新选公共层。新机位 yaw35 = 相机绕竖直轴水平转 35°，elev15 = 仰角增加 15°（同一批轨迹按新机位重渲染，标签与原机位相同）。vx、vy 是世界坐标系里的带符号速度：倒放时画面中的运动方向与标签相反（标签仍是正向仿真的速度），换机位后画面中的方向也会变，所以这两个变量的 Fixed 常为负；DINOv3-L、VGGT-1B 逐帧编码后时间平均，倒放结构上不变，其倒放列等于正常值。', '',
          '| 模型 | 变量 | 读出器 | ' + ' | '.join(f'{c} {h}' if h != '正常' else c for c, h in cols) + ' |',
          '|' + '---|' * (3 + len(cols))]
    for m in MODELS:
        for target in VAR:
            for rd in ('mlp', 'ridge'):
                vals = []
                for c, h in cols:
                    r = ix.get((m, target, rd, c, h))
                    vals.append('—' if r is None or r['test_r2_mean3'] in ('', None) else f"{float(r['test_r2_mean3']):.3f}")
                md.append(f'| {VF.NAME[m]} | {VAR[target]} | {rd.upper() if rd == "mlp" else "ridge"} | ' + ' | '.join(vals) + ' |')
    (OUT / 'merged_table_genesis.md').write_text('\n'.join(md) + '\n')
    return L


def med(C, cond, head, rd, target):
    v = [float(c['test_r2_mean3']) for c in C if c['condition'] == cond and c['head'] == head and c['readout'] == rd and c['target'] == target]
    return (float(np.median(v)), len(v)) if v else (None, 0)


def main():
    NC = night_cells()
    C = cells()
    write_csv(OUT / 'cells.csv', C)
    write_csv(OUT / 'selected_layers.csv', [dict(model=c['model'], batch=c['batch'], target=c['target'], condition=c['condition'],
                                                 head=c['head'], readout=c['readout'], layer=c['layer'], layer_index_0based=c['layer_idx0'],
                                                 rel_depth=c['rel_depth'], per_seed_layers=c['per_seed_layers']) for c in C])
    AN = anchors()
    write_csv(OUT / 'anchors.csv', AN)
    ON = old_vs_new(C, NC)
    write_csv(OUT / 'old_vs_new.csv', ON)
    FD = feature_diffs()
    write_csv(OUT / 'feature_diff_reverse.csv', FD)
    merged(C, NC)
    nmed = {}
    for t in VAR:
        for rd in ('mlp', 'ridge'):
            v = [float(c['test_r2_mean3']) for c in NC if c['condition'] == 'normal' and c['readout'] == rd and c['target'] == t]
            nmed[(t, rd)] = float(np.median(v))
    cam = jl(OUT / 'camera_check.json') if (OUT / 'camera_check.json').exists() else None
    A = []
    w = A.append
    w('Genesis 倒放与改变机位（2026-11-08 晚补跑）')
    w('=' * 100)
    w('做了什么：6 个模型（DINOv3-L、V-JEPA 2.1-L、Qwen3-VL-8B 视觉塔（merger 之前）、LTX-2.5、VGGT-1B、Cosmos-Predict2.5-2B 后训练版）')
    w('  × 5 个物理变量（质量；同一场景平均速率、摩擦系数 μ；带符号速度 vx、vy）× 3 个新观测条件（倒放、新机位 yaw35、新机位 elev15）')
    w('  × Fixed / Refit × MLP / ridge，共 6×5×3×2×2 = 360 格（cells.csv 实有 %d 行）。' % len(C))
    w('协议：完全照搬夜间一轮"时序和形状大表"（直接复用其提取和读出代码，数值实现不变），所以"正常"列与夜间大表逐位相同（同一批读出头、同一个公共层）：')
    w('  数据：Genesis 主集质量批（100 条视频、25 组）、摩擦批（128 条、32 组）、运动批（192 条、48 组）；3 个按组划分（种子 91801/91802/91803，')
    w('    训练/验证/测试约一半/四分之一/四分之一的组），3 个划分测试 R² 取平均。')
    w('  特征：目标掩码池化、全部层；LTX-2.5、Cosmos 用噪声档 t671 的全部层（与夜间相同）。')
    w('  读出：MLP（PCA16 → 128 → 1）和 ridge（标准化 → PCA16 → 岭回归）；超参数和层都只在验证集上选，测试集不参与任何选择。')
    w('  Fixed = 夜间一轮在正常序列、原机位上训练好的读出头和它选出的公共层，原样用于新条件；')
    w('  Refit = 在新条件上重新训练读出头，并在全部层里按 3 个划分验证 R² 平均重新选公共层。')
    w('输入帧：DINOv3-L、V-JEPA 2.1-L、Qwen3-VL-8B 视觉塔、VGGT-1B 输入开头 32 帧（第 0–31 帧）；LTX-2.5（要求 1+8k 帧）和 Cosmos（要求 1+4k 帧）')
    w('  结构上必须 33 帧，输入第 0–32 帧。')
    w('标签：32 帧模型用夜间一轮按 32 帧窗口重算的标签（labels_genesis_w32.csv），LTX-2.5、Cosmos 用以往标签（33 帧窗口），与夜间一轮相同。')
    w('')
    w('一、条件定义')
    w('  倒放：把输入窗口按时间反转。32 帧模型输入第 31,30,…,0 帧；LTX-2.5、Cosmos 输入第 32,31,…,0 帧。标签不变（用正向仿真的物理标签）。')
    w('    倒放时画面中的运动方向与标签相反（标签仍是正向仿真的速度，符号不翻转），所以在正向画面上训练的读出头（Fixed）对 vx、vy 预期给出负的 R²；Refit 在倒放画面上重训，可以学到翻转后的对应关系。DINOv3-L、VGGT-1B 例外：它们对倒放结构上不变（见第四节），倒放列等于正常值。质量、μ、平均速率在时间反转下物理量不变。')
    w('    （注意：倒放视频里物体是"从静止加速"而不是"减速到静止"，摩擦减速的动力学在倒放下并不是物理可行的，所以 μ 和质量虽然作为标签不变，')
    w('    从倒放画面里推断它们仍需要模型对时间方向不敏感。）')
    w('  改变机位：同一批轨迹用两个新机位重新渲染（不是本轮渲染，数据来自 genesis_extension_pack/01_data/01_new_viewpoints/）：')
    w('    yaw35 = 相机绕竖直轴水平转 35°，elev15 = 相机仰角增加 15°，视距、视场角与原机位相同。输入同样是开头 32 帧（LTX-2.5、Cosmos 33 帧）。')
    w('    标签与原机位完全相同（同一条轨迹）。vx、vy 是世界坐标系里的速度，换机位后画面中的运动方向会变，标签不变。')
    if cam:
        y, e = cam['per_view']['yaw35'], cam['per_view']['elev15']
        w('  新机位数据核对（camera_check.json，质量/摩擦/运动三批共 420 条 × 2 个机位）：')
        w(f"    帧数 {y['frames']}（原机位视频 {y['orig_frames']} 帧，只取前 32/33 帧，新机位只存了观察窗口第 0–32 帧）、分辨率 {y['shape']}、uint8、"
          f"帧率 {y['fps']} fps，与原机位一致；")
        w(f"    目标掩码每帧非空（最少 {min(y['min_mask_px'], e['min_mask_px'])} 像素），离画面边缘最少 {min(y['min_border'], e['min_border'])} 像素；")
        w(f"    每条都与原机位同一轨迹：仿真状态文件 states.npz 的 SHA 与主集完全一致、原机位视频 SHA 与锁定清单一致、按位姿回放渲染、"
          f"位置/姿态回放误差 {max(y['max_pos_err'], e['max_pos_err'])}/{max(y['max_quat_err'], e['max_quat_err'])}、回放时原机位重渲染像素差 "
          f"{max(y['orig_view_check_mae'], e['orig_view_check_mae'])}；组号、划分、标签与主集相同。不一致处：{len(cam['problems'])} 条。")
        w('    两套原始相机（主集两批数据本来就有两套相机：视场角 45°/距离 11.2 和 46°/距离 8.3），新机位都是在各自原相机上转动。')
    w('')
    w('二、锚点（先过锚点，再算新格子）')
    w('  每个模型重新提取原机位、正向的正常特征（摩擦批 128 条；DINOv3-L、VGGT-1B、V-JEPA、Qwen 三个批次都有），做两项检查：')
    w('    (a) 夜间一轮的正常读出头原样用在重提的特征上，复现夜间大表的正常列数字；(b) 在重提的摩擦批特征上用同一协议重训，复现夜间逐层结果和公共层。')
    for m in MODELS:
        p = RES / m / 'anchor/anchor_check.json'
        if p.exists():
            a = jl(p)
            w(f"  {VF.NAME[m]:30s} 通过={a['anchor_ok']}；最大差 {a['worst_abs_diff']:.2e}（{'逐位相同' if a['bitwise_identical'] else '允许 ' + format(a['tolerance'], '.0e')}）；"
              f"批次 {sorted({e['task'] for e in a['fixed_heads']})}；重训公共层不一致 {a['refit_layer_mismatch'] or '无'}")
        else:
            w(f"  {VF.NAME[m]:30s} 未完成（见 per_model/{m}/anchor/）")
    w('  详细：anchors.csv、per_model/<模型>/anchor/anchor_check.json。')
    w('')
    w('三、结果（6 个模型的中位数，测试 R²；MLP / ridge；正常 = 夜间大表）')
    w('    变量        正常           倒放 Fixed     倒放 Refit     yaw35 Fixed    yaw35 Refit    elev15 Fixed   elev15 Refit')
    for t in VAR:
        s = f"    {VAR[t].replace('（log10 kg）', ' log10')[:8]:10s}  {nmed[(t, 'mlp')]:.3f}/{nmed[(t, 'ridge')]:.3f}"
        for cond in COND:
            for h in ('fixed', 'refit'):
                a, _ = med(C, cond, h, 'mlp', t)
                b, _ = med(C, cond, h, 'ridge', t)
                s += '   ' + ('  —  ' if a is None else f'{a:.3f}') + '/' + ('  —  ' if b is None else f'{b:.3f}')
        w(s)
    w('  逐模型数字：cells.csv（每格一行）、merged_table_genesis.md。')
    w('')
    w('四、倒放对逐帧模型是否不变（实测，不是假设）')
    w('  DINOv3-L、VGGT-1B 在本管线里逐帧单独编码（每帧 batch = 1）后对 32 帧取时间平均，倒放只改变求和顺序。实测：')
    for r in FD:
        if r['batch'] != 'encoder_check':
            w(f"    {r['model_name']:30s} {r['batch']:10s} 倒放 vs 正向特征：完全相同={r['exactly_equal']}，最大绝对差 {r['max_abs']:.2e}，"
              f"相对 {r['max_abs_rel']:.2e}，逐样本相对范数差中位数 {r['rel_norm_median']:.2e}")
    ec = [r for r in FD if r['batch'] == 'encoder_check']
    if ec:
        w('  编码器层面检查（把第 31..0 帧按倒序真正送进编码器，再与正向逐帧特征比较）：'
          + '；'.join(f"{r['model_name']} {r['episode_id'][-30:]} 逐帧最大差 {r['per_frame_max_abs']:.1e}" for r in ec[:4]) + ' …')
    w('  所以这两个模型的倒放列在结构上等于正常值（Fixed、Refit 与正常列只差浮点舍入），不是读出头的性质。')
    w('  Qwen3-VL-8B 视觉塔按相邻两帧合成一个时间块编码，倒放会改变块内两帧的顺序，所以不是不变的；V-JEPA、LTX-2.5、Cosmos 也不是。')
    w('')
    w('五、新旧对照（old_vs_new.csv）')
    w('  倒放旧数字：2026-11-07 时序控制统一重算表（以往窗口 rint(linspace(0,32,32))、只有岭回归、各划分各自选层，另有"校准"列）〔已被取代〕。')
    w('  改变机位旧数字：2026-11-05 首轮视角迁移（40 项平均、带校准列；camera_summary.csv）〔旧口径〕；DINOv3-L、VGGT-1B、LTX-2.5、Cosmos 能从')
    w('    旧的逐标签结果里取出相同 5 个变量，逐格并列；V-JEPA、Qwen 旧结果只有 40 项平均，不逐格对照。旧口径与本轮不同，只并列、不直接相减。')
    w('  图像编码器 K=6 帧拼接的视角迁移结果不在本轮范围，未改动。')
    w('')
    w('六、文件')
    w('  cells.csv：模型、输入帧、标签版本、批次、变量、条件、Fixed/Refit、读出器、公共层（从 1 开始）、位置序号（从 0 开始）、3 划分测试 R² 均值和各划分值、')
    w('    各划分各自选层的层号和平均。selected_layers.csv、anchors.csv、old_vs_new.csv、feature_diff_reverse.csv、camera_check.json；')
    w('  per_model/<模型>/<批次>/<条件>/：逐层结果 layerwise_<模型>.json、读出头 heads/（Refit）；per_model/<模型>/<批次>/fixed.json 和 fixed_pred_*.npz（Fixed）；')
    w('  merged_table_genesis.csv / .md：夜间 6 个条件 + 本轮 3 个条件，每格注明来源轮次。')
    w('  中间特征按模型在读出头和结果核对齐全后删除（deletion_log.txt）；模型权重、原始数据、视频没有删。')
    (OUT / 'summary.txt').write_text('\n'.join(A) + '\n')
    print('wrote', OUT / 'summary.txt', len(C), 'cells', len(AN), 'anchor rows')


if __name__ == '__main__':
    main()
