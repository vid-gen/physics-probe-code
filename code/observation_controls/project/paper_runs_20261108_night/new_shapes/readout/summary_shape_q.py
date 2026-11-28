"""an earlier pipeline stage: summary of the new-shape columns (no features needed) -> T4/results/genesis_new_shapes/{cells.csv, selected_layers.csv,
summary.txt}.  Cell = model x variable x readout x shape:
  正常序列（主集）: P's main-set normal-condition test R^2 at its val-selected common layer (reference, same window)
  Fixed           : those heads applied unchanged to the new-shape videos (same layer), mean test R^2 over the 3 new splits
  Refit           : heads retrained on the new-shape set, layer + hyper-parameters on its validation groups, mean test R^2
"""
import os
import csv
import json
import sys
from pathlib import Path

T4 = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261108_night'))
RES = T4 / 'results/genesis_new_shapes'
PM = RES / 'per_model'
P_RES = T4 / 'results/genesis_temporal/per_model'
OLD = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261107_fill/results/genesis_shape/cells.csv'))
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
NAMES = {'dinov3_vitl16': 'DINOv3-L', 'vjepa21_vitl': 'V-JEPA 2.1-L', 'qwen3vl_8b_vis': 'Qwen3-VL-8B 视觉塔', 'ltx25_22b': 'LTX-2.5',
         'vggt_1b': 'VGGT-1B', 'cosmos25_2b': 'Cosmos-Predict2.5-2B 后训练版'}
WIN = {'dinov3_vitl16': '第0–31帧', 'vjepa21_vitl': '第0–31帧', 'qwen3vl_8b_vis': '第0–31帧', 'vggt_1b': '第0–31帧',
       'ltx25_22b': '第0–32帧', 'cosmos25_2b': '第0–32帧'}
TT = [('mass', 'mass_log10', '质量（log10 kg）'), ('friction', 'speed_mean', '平均速率'), ('friction', 'friction', '摩擦系数 μ'),
      ('kinematics', 'vx', '带符号速度 vx'), ('kinematics', 'vy', '带符号速度 vy')]
RDN = {'ridge': '岭回归', 'mlp': 'MLP'}


def j(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def main():
    rows, sel_rows, miss = [], [], []
    for m in MODELS:
        F = j(PM / m / 'fixed/fixed.json')
        Fc = {(c['task'], c['shape'], c['target'], c['readout']): c for c in F['cells']} if F else {}
        for task, target, tname in TT:
            N = j(P_RES / m / task / 'normal' / f'layerwise_{m}.json')
            for rd in ('ridge', 'mlp'):
                row = dict(model=m, model_name=NAMES[m], window=WIN[m], task=task, target=target, target_name=tname, readout=rd,
                           normal_main=N['selected'][target][rd]['common_test_r2'] if N else None,
                           normal_main_layer=N['selected'][target][rd]['common_layer'] if N else None)
                for shape in ('box', 'cylinder'):
                    c = Fc.get((task, shape, target, rd))
                    row[f'{shape}_fixed'] = c['test_r2_mean3'] if c else None
                    row[f'{shape}_fixed_allvideos'] = c['all_r2_mean3'] if c else None
                    row[f'{shape}_fixed_layer'] = c['layer'] if c else None
                    R = j(PM / m / task / shape / 'refit' / f'layerwise_{m}.json')
                    s = R['selected'][target][rd] if R else None
                    row[f'{shape}_refit'] = s['common_test_r2'] if s else None
                    row[f'{shape}_refit_layer'] = s['common_layer'] if s else None
                    row[f'{shape}_refit_val'] = s['common_val_r2'] if s else None
                    row[f'{shape}_refit_perseedsel'] = s['per_seed_mean3_test_r2'] if s else None
                    if s:
                        sel_rows.append(dict(model=m, task=task, target=target, readout=rd, shape=shape, mode='refit',
                                             layer=s['common_layer'], per_seed_layers=' '.join(map(str, s['per_seed_layers'])),
                                             val_r2_mean3=s['common_val_r2']))
                    if c:
                        sel_rows.append(dict(model=m, task=task, target=target, readout=rd, shape=shape, mode='fixed',
                                             layer=c['layer'], per_seed_layers=' '.join(map(str, c['per_seed_layers'])),
                                             val_r2_mean3=None))
                    if not (c and s):
                        miss.append((m, task, shape, rd))
                rows.append(row)
    RES.mkdir(parents=True, exist_ok=True)
    for name, rr in (('cells.csv', rows), ('selected_layers.csv', sel_rows)):
        if rr:
            with (RES / name).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)

    def fmt(v, l=None):
        if v is None:
            return '   —   '
        return f'{v:7.3f}' + (f'({l:2d})' if l is not None else '')
    L = ['Genesis 新形状（方块、圆柱）读出结果：质量、平均速率、摩擦系数 μ、带符号速度 vx / vy',
         '',
         '数字是测试集 R²（3 种按组划分的平均）；括号里是选中的层（从 1 开始的 block 序号，VGGT 的 0 = 图块编码器输出）。',
         '正常序列（主集）= 主集正常输入、在主集验证集上选层的结果（同一输入窗口，作参照）；',
         '固定读出头 = 主集正常序列上训练好的读出头和层原样用于新形状视频；',
         '重新训练 = 在新形状数据上按 3 种划分重新训练读出头，层和超参数都在新形状验证集上从全部层里选。',
         '输入：视频开头 32 帧（第 0–31 帧）；LTX-2.5 和 Cosmos 结构上需要 1+8k / 1+4k 帧，输入第 0–32 帧（33 帧）。',
         '标签按各自的输入窗口从仿真状态文件重算（平均速率、vx、vy 是观察窗口内的平均；质量、μ 与窗口无关）。', '']
    for rd in ('ridge', 'mlp'):
        L.append(f'== 读出器：{RDN[rd]} ==')
        L.append(f'{"模型":24s}{"变量":16s}{"正常序列(主集)":>16s} | {"方块 固定头":>10s} {"方块 重新训练":>14s} | {"圆柱 固定头":>10s} {"圆柱 重新训练":>14s}')
        for r in rows:
            if r['readout'] != rd:
                continue
            L.append(f'{r["model_name"]:24s}{r["target_name"]:16s}{fmt(r["normal_main"], r["normal_main_layer"]):>16s} | '
                     f'{fmt(r["box_fixed"]):>10s} {fmt(r["box_refit"], r["box_refit_layer"]):>14s} | '
                     f'{fmt(r["cylinder_fixed"]):>10s} {fmt(r["cylinder_refit"], r["cylinder_refit_layer"]):>14s}')
        L.append('')
    L.append('锚点（上一轮新形状结果的复现：上一轮的输入窗口和标签、上一轮重新训练选中的层，摩擦批与运动批）：')
    for m in MODELS:
        A = j(PM / m / 'anchor_old/anchor_check.json')
        if A:
            L.append(f'  {NAMES[m]:26s} 对齐={A["anchor_ok"]}  最大差 岭回归 {A["max_abs_diff"]["ridge"]:.2e}  MLP {A["max_abs_diff"]["mlp"]:.2e}'
                     f'  （{len(A["checks"])} 格）')
        else:
            L.append(f'  {NAMES[m]:26s} 尚未完成')
    if miss:
        L.append('')
        L.append(f'缺少的格子：{len(miss)} 个（例如 {miss[:3]}）')
    (RES / 'summary.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
