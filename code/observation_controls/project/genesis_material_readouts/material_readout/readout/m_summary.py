"""Assemble material results without loading features; incomplete cells stay explicit.
--results-root supports isolated mock results. ABO tables are read-only inputs.
"""
from __future__ import annotations
import argparse
import csv
import json
import statistics
from pathlib import Path

T6=Path(__file__).resolve().parents[2]
ROOT=T6.parent
MODELS=('dinov3_vitl16','vjepa21_vitl','qwen3vl_8b_vis','ltx25_22b','vggt_1b','cosmos25_2b')
NAME=dict(zip(MODELS,('DINOv3-L','V-JEPA 2.1-L','Qwen3-VL-8B 视觉塔（merger 之前）','LTX-2.5','VGGT-1B','Cosmos-Predict2.5-2B 后训练版')))
COND={'normal':'正常序列','static':'重复首帧','terminal':'重复末帧','shuffle':'两帧块乱序','reverse':'倒放','yaw35':'机位 yaw35','elev15':'机位 elev15','box':'新形状·方块','cylinder':'新形状·圆柱'}
SEEDS=('91801','91802','91803')
DEFAULT_MANIFEST=ROOT/'genesis_material_pack/02_labels_and_splits/manifest_material.json'
ABO_OLD=ROOT/'temporal_and_shape_controls/results/abo_turntable_material_temporal/cells.csv'
ABO_NEW=ROOT/'reverse_view_and_material_controls/results/abo_turntable_material_reverse_view/cells.csv'

def loadj(path):
    return json.loads(path.read_text()) if path.is_file() else None

def csvrows(path):
    if not path.is_file(): return []
    with path.open(newline='') as f: return list(csv.DictReader(f))

def write_csv(path,rows,fields=()):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(fields)
    for row in rows:
        for key in row:
            if key not in keys: keys.append(key)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def manifest_info(path):
    j=loadj(path)
    rows=j.get('rows',[]) if isinstance(j,dict) else j or []
    k=len({r['material_idx'] for r in rows})
    info={}
    for cond in COND:
        dataset=cond if cond in ('yaw35','elev15','box','cylinder') else 'orig'
        rr=[r for r in rows if r.get('set','orig')==dataset]
        info[cond]={'K':k or '', 'n_videos':len(rr) or '', 'n_groups':len({r['group'] for r in rr}) or '',
                    'design':';'.join(sorted({r.get('design','') for r in rr})),
                    'classes':';'.join(dict(sorted({int(r['material_idx']):str(r['material']) for r in rows}.items())).values())}
    return info

def confusion(out,model,cond,reader,mode,matrix,classes):
    if not matrix: return ''
    path=out/'confusion'/f'{model}_{cond}_{reader}_{mode}.csv'
    labels=classes if isinstance(classes,list) and len(classes)==len(matrix) else [str(i) for i in range(len(matrix))]
    write_csv(path,[dict(truth=label,**{f'pred_{c}':v for c,v in zip(labels,row)}) for label,row in zip(labels,matrix)],['truth']+[f'pred_{c}' for c in labels])
    return str(path.relative_to(out))

def cells(out,models,info):
    rows=[]
    for model in models:
        base=out/'per_model'/model
        fx=loadj(base/'fixed.json') or {}
        for cond in COND:
            jr=loadj(base/cond/f'layerwise_{model}.json') or {}
            for reader in ('mlp','ridge'):
                rd=jr.get('readers',{}).get(reader)
                for mode in ('fixed','refit'):
                    frames=33 if model in ('ltx25_22b','cosmos25_2b') else 32
                    row=dict(model=model,model_name=NAME[model],condition=cond,condition_name=COND[cond],readout=reader,mode=mode,head=mode,
                             window=f'w{frames}',input_frames=f'第 0–{frames-1} 帧（{frames} 帧窗口）',**info[cond],
                             random_level='',status='未完成',layer='',layer_idx0='',val_balanced_accuracy_mean3='',test_balanced_accuracy_mean3='',
                             **{f'test_balanced_accuracy_{s}':'' for s in SEEDS},confusion_csv='',source='Genesis 合成滑动物体')
                    record=None
                    if rd is not None and (mode=='refit' or cond=='normal'):
                        if (base/cond/'HEADS_VERIFIED').is_file():
                            idx=rd['common_idx']
                            vals=[rd['splits'][s]['layers'][idx]['test_balanced_accuracy'] for s in SEEDS]
                            record={'layer':rd['common_layer'],'idx':idx,'test_balanced_accuracy_mean3':rd['mean_test_balanced_accuracy'],
                                    'test_balanced_accuracy_per_seed':vals,'confusion_matrix':rd.get('confusion_matrix')}
                            row['val_balanced_accuracy_mean3']=rd.get('mean_val_balanced_accuracy','')
                            row['per_seed_selected_layers']=';'.join(str(rd['splits'][s]['layers'][rd['splits'][s]['selected_idx']]['layer']) for s in SEEDS)
                    elif mode=='fixed' and (base/'FIXED_DONE').is_file():
                        record=next((x for x in fx.get('cells',[]) if x['cond']==cond and x['readout']==reader),None)
                    origin=jr if mode=='refit' or cond=='normal' else fx
                    k=origin.get('K',row['K'])
                    row['K']=k
                    row['random_level']=1/int(k) if k else ''
                    classes=origin.get('classes',[])
                    if classes: row['classes']=';'.join(map(str,classes))
                    if record is not None:
                        row.update(status='完成',layer=record['layer'],layer_idx0=record.get('idx',''),test_balanced_accuracy_mean3=record['test_balanced_accuracy_mean3'])
                        row.update({f'test_balanced_accuracy_{s}':v for s,v in zip(SEEDS,record['test_balanced_accuracy_per_seed'])})
                        row['confusion_csv']=confusion(out,model,cond,reader,mode,record.get('confusion_matrix'),classes)
                    rows.append(row)
    return rows

def anchors(out,models):
    rows=[]
    for model in models:
        base=out/'per_model'/model/'anchor'
        j=loadj(base/'anchor_check.json')
        status='通过' if (base/'ANCHOR_OK').exists() else '失败' if (base/'ANCHOR_FAIL').exists() else '未完成'
        if not j: rows.append(dict(model=model,model_name=NAME[model],status=status));continue
        row=dict(model=model,model_name=NAME[model],status=status,details=str((base/'anchor_check.json').relative_to(out)))
        for key,value in j.items():
            if isinstance(value,(str,int,float,bool)) or value is None: row[key]=value
            else: row[key]=json.dumps(value,ensure_ascii=False,separators=(',',':'))
        rows.append(row)
    return rows

def abo_index(old,new):
    result={}
    for r in csvrows(old):
        cond={'ordered':'normal'}.get(r['cond'],r['cond'])
        for mode in ('fixed','refit'):
            result[r['model'],cond,r['readout'],mode]={'value':r.get(f'{mode}_test',''),'layer':r.get(f'{mode}_layer',''),'source':str(old),'status':'完成' if r.get(f'{mode}_test','') else '未完成'}
    for r in csvrows(new):
        if r.get('mode') not in ('fixed','refit'): continue
        result[r['model'],r['cond'],r['readout'],r['mode']]={'value':r.get('test',''),'layer':r.get('layer',''),'source':str(new),'status':'完成' if r.get('test','') else '未完成'}
    return result

def merged(out,rows,old,new,models):
    ix=abo_index(old,new)
    joined=[]
    source={(r['model'],r['condition'],r['readout'],r['mode']):r for r in rows}
    for model in models:
        for cond in list(COND)+['view180']:
            for reader in ('mlp','ridge'):
                for mode in ('fixed','refit'):
                    gen=source.get((model,cond,reader,mode),{})
                    ar=ix.get((model,cond,'mlp' if reader=='mlp' else 'ridgecls',mode),{})
                    lda=ix.get((model,cond,'lda',mode),{}) if reader=='ridge' else {}
                    joined.append(dict(model=model,model_name=NAME[model],condition=cond,condition_name=COND.get(cond,'环绕视频起始方位角 +180°（机位替代）'),readout=reader,mode=mode,
                        Genesis_材质=gen.get('test_balanced_accuracy_mean3') if gen.get('status')=='完成' else '未完成',Genesis_K=gen.get('K',''),Genesis_公共层=gen.get('layer',''),
                        ABO_材质=ar.get('value') or '未完成',ABO_公共层=ar.get('layer',''),
                        ABO_指标='配对判断平衡准确率（随机 0.5）' if reader=='mlp' else '8 类 ridge 分类平衡准确率（随机 0.125）',
                        ABO_LDA配对判断=lda.get('value','') or ('未完成' if reader=='ridge' else ''),
                        ABO_来源=ar.get('source',''),note='两者不是同一数据；Genesis 为 K 类分类、三个按组划分，ABO 配对判断或 8 类 ridge 分类、单一物体划分。机位定义不对应；新形状无 ABO 对应。'))
    write_csv(out/'material_comparison.csv',joined)
    md=['# 材质读出并列表','', 'Genesis 与 ABO 不是同一数据：前者是 K 类合成滑动物体分类（随机 1/K），三个按组划分；后者来自真实商品环绕视频、单一物体划分。ABO 的 MLP 是配对判断（随机 0.5），ridge 是补充的 8 类分类（随机 0.125）；线性配对参照为 LDA。数值只并列，不计算跨数据差值。', '',
        '机位 yaw35 / elev15 与 ABO 起始方位角 +180°（view180）分别列出；方块和圆柱没有 ABO 对应。缺失项目写“未完成”。','',
        '| 模型 | 条件 | 读出器 | 模式 | Genesis 材质 | ABO 材质 | ABO 线性配对 LDA |','|---|---|---|---|---|---|---|']
    fmt=lambda v:f'{float(v):.4f}' if v not in ('','未完成',None) else v or '—'
    for r in joined:
        md.append('| '+' | '.join(map(str,[r['model_name'],r['condition_name'],r['readout'],r['mode'].capitalize(),fmt(r['Genesis_材质']),fmt(r['ABO_材质']),fmt(r['ABO_LDA配对判断'])]))+' |')
    (out/'material_comparison.md').write_text('\n'.join(md)+'\n')

def cylinder_sensitivity_appendix(out):
    """Append conclusions only for a complete, internally consistent 24-cell table."""
    from decimal import Decimal, InvalidOperation

    path=out/'cylinder_group_exclusions.csv'
    if not path.is_file(): return []
    lines=['', '附录：圆柱列剔除 11 组的敏感性检查',
        '仅对新形状·圆柱剔除设计 B 的 11 组、66 条视频，保留 37 组；沿用种子 91801/91802/91803 的原组划分删除，不重新划分。',
        'Fixed 的正常序列读出头与公共层不变；Refit 在保留的训练/验证组上按完整协议重新选择公共层、超参数并拟合，主 Refit 头只在保留组测试的结果另作对照。',
        '附表：cylinder_group_exclusions.csv；差值定义为剔除后均值减主结果均值，稳健阈值为绝对差不超过 0.05。']
    required=['模型','读出器','设置','主结果均值','剔除后均值','差值']
    required += [f'{prefix}_{seed}' for prefix in ('主结果','剔除后') for seed in SEEDS]
    expected={(m,r,s) for m in MODELS for r in ('MLP','ridge') for s in ('Fixed','Refit')}
    checked={}
    try:
        with path.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            header=reader.fieldnames or []
            if len(header)!=len(set(header)): raise ValueError('附表列名重复')
            missing=[key for key in required if key not in header]
            if missing: raise ValueError('缺少关键列：'+ '、'.join(missing))
            records=list(reader)
        if len(records)!=24: raise ValueError(f'应有 24 格，实际 {len(records)} 格')
        tolerance=Decimal('1e-9')
        def number(row,key):
            try: value=Decimal(row.get(key) or '')
            except (InvalidOperation,TypeError): raise ValueError(f'{key} 不是有效数值') from None
            if not value.is_finite(): raise ValueError(f'{key} 不是有限数值')
            return value
        for row in records:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('附表行列数与表头不一致')
            key=tuple(row[field] for field in ('模型','读出器','设置'))
            if key not in expected: raise ValueError('非法格子：'+ '/'.join(key))
            if key in checked: raise ValueError('重复格子：'+ '/'.join(key))
            means=[]
            for prefix in ('主结果','剔除后'):
                values=[number(row,f'{prefix}_{seed}') for seed in SEEDS]
                mean=number(row,f'{prefix}均值')
                if any(value<0 or value>1 for value in values+[mean]):
                    raise ValueError('/'.join(key)+f' 的{prefix}平衡准确率不在 [0,1]')
                if abs(mean-sum(values)/3)>tolerance:
                    raise ValueError('/'.join(key)+f' 的{prefix}均值与三个种子不一致')
                means.append(mean)
            delta=means[1]-means[0]
            if abs(number(row,'差值')-delta)>tolerance:
                raise ValueError('/'.join(key)+' 的差值与均值不一致')
            checked[key]=(means[0],means[1],delta)
        if set(checked)!=expected: raise ValueError('24 格组合不完整')
    except (OSError,UnicodeError,csv.Error,ValueError,InvalidOperation) as exc:
        lines.append(f'附表未通过完整性检查：{exc}。不能据此作出完整稳健结论。')
        return lines
    lines.append('附表摘要（主结果均值 → 剔除后均值；差值）：')
    for model in MODELS:
        for readout in ('MLP','ridge'):
            for setting in ('Fixed','Refit'):
                before,after,delta=checked[model,readout,setting]
                lines.append(f'  {NAME[model]} {readout} {setting}：{before:.6f} → {after:.6f}；{delta:+.12g}。')
    deltas=[values[2] for values in checked.values()]
    lines.append(f'24 格差值：最大绝对值 {max(map(abs,deltas)):.12g}；平均有符号差 {sum(deltas)/24:+.12g}。')
    threshold_tolerance=Decimal('1e-12')
    sensitive=[(key,values[2]) for key,values in checked.items() if abs(values[2])>Decimal('0.05')+threshold_tolerance]
    if not sensitive:
        lines.append('主结果稳健：24 格均值差全部 |差值| ≤ 0.05。')
    else:
        lines.append('以下格子对这些视频敏感（|差值| > 0.05）：')
        for (model,readout,setting),delta in sensitive:
            lines.append(f'  {NAME[model]} {readout} {setting}：差值 {delta:+.12g}。')
    return lines

def summary(out,rows,an,fd,info):
    complete=[r for r in rows if r['status']=='完成']
    lines=['Genesis 材质分类读出','',
        f'规模：计划表 {len(rows)} 格，完成 {len(complete)} 格，其余 {len(rows)-len(complete)} 格未完成。分类数以实际清单和结果为准。',
        '数据：设计 A 的正常、重复首帧、重复末帧、两帧块乱序、倒放、yaw35、elev15 共用轨迹与组划分；设计 B 的方块、圆柱采用自己的按组划分。']
    for cond in ('normal','yaw35','elev15','box','cylinder'):
        i=info[cond]; lines.append(f"  {COND[cond]}：{i['n_videos'] or '未完成'} 条视频、{i['n_groups'] or '未完成'} 组，K={i['K'] or '未完成'}。")
    lines += ['协议：种子 91801/91802/91803 按组约 1/2、1/4、1/4 分训练、验证、测试；指标为 K 类宏平均召回（平衡准确率，随机 1/K）。',
        '原形状与新形状·方块都是 0.45 m 立方体；后者使用设计 B 的新抽样条件，圆柱是与设计 B 方块配对的等体积竖直圆柱。',
        '条件：重复首帧将第 0 帧填满窗口；重复末帧将第 31 帧（33 帧模型为第 32 帧）填满；两帧块乱序沿用固定块置换（33 帧模型第 16 帧留原位）；倒放反转整个窗口。',
        '特征为全部层、目标掩码池化；DINOv3-L、V-JEPA 2.1-L、Qwen3-VL-8B 视觉塔、VGGT-1B 输入第 0–31 帧，LTX-2.5、Cosmos 结构要求 33 帧，输入第 0–32 帧；后两者使用噪声档 t671。',
        'ridge：标准化→训练集 PCA16→one-hot 岭回归；alpha=10^-3…10^3。MLP：PCA16→128→K，ReLU、softmax 交叉熵，AdamW lr=0.001，wd={0.01,0.1,1.0}，epochs={100,200,400,800,1600}。',
        '层与超参数只在验证集选择，公共层按三个划分验证平衡准确率平均选择；并列依次比较验证损失，再按规定选择较简单配置、较浅层。选好后训练+验证重新拟合，测试集只报告。',
        'Fixed：正常序列训练出的公共层和读出头，原样用于其余条件；Refit：每个条件重新拟合和选层。正常列的 Fixed 与 Refit 是同一批读出头。',
        '重复首帧 Refit 只能用外观；正常 Refit 与它的差可以看作滑动动力学对材质读出的贡献。这是本数据与本协议下的比较。', '', '已完成结果：']
    for reader in ('mlp','ridge'):
        for cond in COND:
            vals=[float(r['test_balanced_accuracy_mean3']) for r in complete if r['readout']==reader and r['condition']==cond and r['mode']=='refit']
            if vals: lines.append(f'  {reader} {COND[cond]} Refit：{len(vals)} 个模型的测试平衡准确率中位数 {statistics.median(vals):.4f}。')
    if not complete: lines.append('  尚无完整材质分类结果，不能据此判断模型表现或外观/动力学贡献。')
    for reader in ('mlp','ridge'):
        ix={(r['model'],r['condition']):r for r in complete if r['readout']==reader and r['mode']=='refit'}
        diffs=[float(v['test_balanced_accuracy_mean3'])-float(ix[m,'static']['test_balanced_accuracy_mean3']) for (m,c),v in ix.items() if c=='normal' and (m,'static') in ix]
        if diffs: lines.append(f'  {reader} 正常减重复首帧 Refit：{len(diffs)} 个模型，中位差 {statistics.median(diffs):+.4f}。')
    lines += ['', '锚点：'+ '；'.join(f"{r['model_name']} {r['status']}" for r in an),
        '结构性不变必须以实测为准：DINOv3-L、VGGT-1B 逐帧后时间平均，乱序和倒放只改变求和顺序；Qwen 按两帧块编码，乱序应不变而倒放改变块内顺序。']
    if not fd: lines.append('  特征差实测未完成，feature_diff.csv 当前无数值。')
    else:
        for r in fd: lines.append(f"  {NAME.get(r.get('model'),r.get('model'))} {r.get('cond','')}：最大绝对差 {r.get('max_abs','未完成')}，相对范数差中位数 {r.get('rel_norm_median','未完成')}。")
    lines += ['像素统计和运动基线：见 baselines.csv；只有完成同协议拟合后才能判断颜色统计或运动是否足以决定类别。',
        'ABO 并列：见material_comparison.md/.csv；两者不是同一数据，ABO 配对判断与这里 K 类分类的指标语义不同，不直接相减。',
        '文件：cells.csv 含每格三个划分与均值、公共层、窗口、类别数和随机水平；selected_layers.csv、anchors.csv、feature_diff.csv；confusion/ 为三个测试划分合计混淆矩阵（行是真值、列是预测）。',
        '未完成格子保留在表中；读出头、逐层结果和预测保留，中间特征完成核验后按模型清理，记录在 deletion_log.txt。']
    measured=[b for b in csvrows(out/'baselines.csv') if b.get('status')=='完成']
    if measured:
        lines += ['', '参照基线实测（相同三个按组划分；以下均为测试平衡准确率）：']
        for b in measured:
            label='首帧掩码内像素统计' if b['baseline']=='pixels' else '前32帧运动统计'
            lines.append(f"  {b['set']} {label} {b['readout']}：{float(b['test_balanced_accuracy_mean3']):.4f}；随机水平 {float(b['random_level']):.4f}。")
        lines.append('接近随机水平表示该组统计量在当前协议下区分能力有限；接近1则说明这些统计量已能高度预测类别，解读模型结果时需一并考虑。')
    lines += cylinder_sensitivity_appendix(out)
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')
    (out/'readout_guide.txt').write_text('读出头在 per_model/<模型>/<条件>/heads/，逐层逐划分保存预处理与头参数。\nlayerwise_<模型>.json 记录所选超参数、验证/测试指标及头与预测文件路径。\n重放：import m_cls; scores=m_cls.predict(head_path, X_该层, device=头文件记录的原设备)；分类取 argmax。同设备重放已逐位核验，跨 CPU/GPU 设备不保证逐位。\nFixed 原样使用正常条件的公共层与同种子读出头；固定条件测试预测保存在 fixed_predictions/。\nHEADS_VERIFIED 表示保存头重放已逐位核验；ANCHOR_OK 表示回归锚点及分类独立核验通过；FIXED_DONE 表示所有迁移条件完成。\n层和超参数不得使用测试集选择。完整路径与元数据见对应 JSON。\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-root',type=Path,default=T6/'results/genesis_material')
    ap.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    ap.add_argument('--models',default=','.join(MODELS))
    ap.add_argument('--abo-old',type=Path,default=ABO_OLD)
    ap.add_argument('--abo-new',type=Path,default=ABO_NEW)
    a=ap.parse_args(); models=a.models.split(','); assert set(models)<=set(MODELS)
    out=a.results_root;out.mkdir(parents=True,exist_ok=True)
    info=manifest_info(a.manifest);c=cells(out,models,info);an=anchors(out,models)
    fd=[r for model in models for r in csvrows(out/'per_model'/model/'feature_diff.csv')]
    write_csv(out/'cells.csv',c)
    write_csv(out/'selected_layers.csv',[{k:r.get(k,'') for k in ('model','condition','readout','mode','status','layer','layer_idx0','val_balanced_accuracy_mean3','per_seed_selected_layers')} for r in c])
    write_csv(out/'anchors.csv',an,['model','model_name','status'])
    write_csv(out/'feature_diff.csv',fd,['model','cond','reference','n','max_abs','rel_norm_median','rel_norm_max','exactly_equal'])
    merged(out,c,a.abo_old,a.abo_new,models);summary(out,c,an,fd,info)
    print(f'wrote {out}: {len(c)} cells, {sum(r["status"]=="完成" for r in c)} completed')

if __name__=='__main__': main()
