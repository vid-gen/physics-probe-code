"""Result tables and evidence-based preregistered decisions (missing != null)."""
from __future__ import annotations
import json
import os
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from .metrics import METRICS,evaluate_repeated,paired_repeated,paired_metric_difference,holm,metric_difference_repeated,stratified_paired_samples

ROOT=Path(os.environ.get('OUTPUT_ROOT', '.'))
H1_VIDEOS=('vjepa2_vitg_384','vjepa21_vitG')
H2_PAIRS=(('cosmos25_2b_act','cosmos25_2b'),
          ('cosmos25_2b_policy','cosmos25_2b'),
          ('wow_1p3b','wan21_1p3b'),('wow_1p3b_i2v','wan21_1p3b'))

def _ci_only(result):
    """Exploratory model differences expose CI, never significance fields."""
    return {k:v for k,v in result.items()
            if k!='p' and not k.startswith(('p_','sig'))}

def _oriented_pair(pairs,a,b):
    z=next((x for x in pairs if {x['model_a'],x['model_b']}=={a,b}),None)
    if z is None:return None
    if z['model_a']==a:return dict(z)
    return {**z,'model_a':a,'model_b':b,'delta':-z['delta'],
            'lo':-z['hi'],'hi':-z['lo'],'lo90':-z['hi90'],'hi90':-z['lo90']}

def _atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)

def _flat(m):
    out={k:v for k,v in m.items() if k!='ci'}
    for k,v in m.get('ci',{}).items():
        out[k+'_lo']=v['lo'];out[k+'_hi']=v['hi']
    return out

def _read_predictions(path,row,control='main'):
    f=pd.read_csv(path,keep_default_na=False)
    if not len(f): return f
    defaults={'row':row,'head':'R2','seed':0,'control':control,'difficulty':'Unknown'}
    for k,v in defaults.items():
        if k not in f: f[k]=v
    def canonical_control(value):
        value=str(value)
        if value.startswith('H3_sigma_'):
            label=value[len('H3_sigma_'):]
            if not label.startswith('t'):
                try:
                    number=float(label);label='t'+str(round(number*1000 if abs(number)<=1 else number))
                except ValueError:pass
            return 'H3_sigma_'+label
        return value
    f['control']=f.control.map(canonical_control)
    return f

def build_tables(root=ROOT,n_boot=2000,device='cuda'):
    root=Path(root);base=root/'diffusion_encoder/results/intphys_v3'; dest=base/'summary';dest.mkdir(parents=True,exist_ok=True)
    frames=[]; pending=[]
    for folder in sorted(base.iterdir()):
        if not folder.is_dir() or folder.name=='summary': continue
        marker=folder/'metrics.json'
        if not marker.exists():
            if (folder/'incomplete.json').exists():pending.append(folder.name)
            continue
        meta=json.loads(marker.read_text())
        if meta.get('status','complete')!='complete':pending.append(folder.name);continue
        p=folder/'oof_predictions.csv'
        if not p.exists():pending.append(folder.name);continue
        frames.append(_read_predictions(p,folder.name))
        for extra in ['sigma_predictions.csv','surprise_predictions.csv','pca_predictions.csv']:
            if (folder/extra).exists():frames.append(_read_predictions(folder/extra,folder.name))
        cp=folder/'controls_predictions.csv'
        if cp.exists():frames.append(_read_predictions(cp,folder.name,'unknown'))
        else:
            for p in sorted((folder/'controls').glob('*/oof_predictions.csv')):
                frames.append(_read_predictions(p,folder.name,p.parent.name))
    data=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    rows=[];law_rows=[]
    if len(data):
        for key,f in data.groupby(['row','dataset','head','control'],sort=True):
            info=dict(zip(['row','dataset','head','control'],key))
            rows.append({**info,**_flat(evaluate_repeated(f,n_boot=n_boot,device=device))})
            for (law,difficulty),z in f.groupby(['law','difficulty'],sort=True):
                law_rows.append({**info,'law':law,'difficulty':difficulty,**_flat(evaluate_repeated(z,n_boot=n_boot,device=device))})
            for law,z in f.groupby('law',sort=True):
                law_rows.append({**info,'law':law,'difficulty':'ALL',**_flat(evaluate_repeated(z,n_boot=n_boot,device=device))})
    table=pd.DataFrame(rows)
    cols=['row','dataset','head','control',*METRICS]
    if table.empty:table=pd.DataFrame(columns=cols)
    table[table.control=='main'].to_csv(dest/'table_main.csv',index=False)
    pd.DataFrame(law_rows,columns=None if law_rows else cols+['law','difficulty']).to_csv(dest/'table_by_law.csv',index=False)
    table[table.control!='main'].to_csv(dest/'table_controls.csv',index=False)
    table[table.control.astype(str).str.upper().str.startswith('LOCO')].to_csv(dest/'table_loco.csv',index=False)
    hypotheses=assess_hypotheses(data,table,n_boot,device)
    feature_root=root/'features/intphys'
    expected=sorted(p.name for p in feature_root.iterdir() if p.is_dir()) if feature_root.exists() else []
    completed_rows=sorted(data.row.unique().tolist()) if len(data) else []
    pending=sorted(set(pending)|(set(expected)-set(completed_rows)))
    hypotheses['pending_rows']=pending
    hypotheses['coverage']={'expected_feature_rows':expected,'completed_rows':completed_rows,'provisional':bool(pending)}
    if pending:
        for decision in hypotheses['decisions'].values():
            if decision['status']!='pending':
                decision['status']='provisional_'+decision['status']
                decision['coverage_note']='some extracted rows have not finished the readout; the current decision is not final for all preregistered rows'
    _atomic_json(dest/'hypotheses.json',hypotheses)
    _write_readme(dest,len(table[table.control=='main']),pending)
    return {'summary_dir':str(dest),'main_entries':len(table[table.control=='main']),'pending_rows':pending}

def assess_hypotheses(data,table,n_boot=2000,device='cuda'):
    decisions={f'H{i}':{'status':'pending','reason':'the required complete OOF predictions or controls are not yet available'} for i in range(1,9)}
    out={'primary_head':'R2-LSE','n_boot':n_boot,'decisions':decisions,'comparisons':[],
         'seed_matching_policy':{'main_and_sigma_comparisons':'identical seed sets; main retains seeds 0/1/2',
                                 'main_vs_C3_or_LOCO':'restrict main to the control seed set (section14: seed0); paired validation remains strict'},
         'rules_version':'intphys_plan_v1.0 §8 + I3 §5 + §14 + §21 D3; missing evidence stays pending'}
    if data.empty:return out
    d=data[data['head'].isin(['R2','R2_lse','R2-LSE'])].copy()
    if d.empty:return out
    main=d[d.control=='main'];i2=main[main.dataset=='intphys2']
    def subset(row,control='main',dataset='intphys2'):
        z=d[(d.row==row)&(d.dataset==dataset)&(d.control==control)]
        return z if len(z) else None
    def comparison(a,b,metric='auroc',include_p=True):
        z=paired_repeated(a,b,metric=metric,n_boot=n_boot,device=device)
        if not include_p:z=_ci_only(z)
        z.update(matched_seeds=sorted(int(s) for s in a.seed.unique()),seed_matching_policy='identical_seed_sets')
        return z
    def control_main(a,b):
        seeds=set(b.seed)
        if not seeds or not seeds.issubset(set(a.seed)):return None
        return a[a.seed.isin(seeds)]
    def control_comparison(a,b):
        matched=control_main(a,b)
        if matched is None:return None
        try:z=comparison(matched,b)
        except ValueError:return None
        z.update(seed_matching_policy='restrict_main_to_control_seeds',
                 source_main_seeds=sorted(int(s) for s in a.seed.unique()))
        return z
    pairs=[]
    names=sorted(i2.row.unique())
    scores={r:evaluate_repeated(subset(r),n_boot=0,device=device)['auroc'] for r in names}
    imgs=[r for r in names if r.endswith('_frame')]
    best_image=max(imgs,key=scores.get) if imgs else None
    family=[('H1',a,best_image) for a in H1_VIDEOS]+[('H2',a,b) for a,b in H2_PAIRS]
    family_keys={frozenset((a,b)) for _,a,b in family if b is not None}
    for a,b in combinations(names,2):
        registered=frozenset((a,b)) in family_keys
        z=comparison(subset(a),subset(b),include_p=registered)
        z.update(model_a=a,model_b=b);pairs.append(z)
    lookup={frozenset((z['model_a'],z['model_b'])):z for z in pairs}
    slots=[lookup.get(frozenset((a,b))) if b is not None else None for _,a,b in family]
    adj=holm([z['p_value'] if z is not None else 1. for z in slots])
    for z,p in zip(slots,adj):
        if z is not None:z['p_holm']=p
    out['comparisons']=pairs
    out['holm_family']={'size':6,'available':sum(z is not None for z in slots),
        'tests':[{'hypothesis':h,'model_a':a,'model_b':b,'available':z is not None}
                 for (h,a,b),z in zip(family,slots)],
        'missing_test_policy':'p=1 placeholder; fixed six-test family',
        'baseline_selection':'highest mean OOF AUROC among all *_frame primary rows (explicit scope)',
        'other_comparisons':'estimates and paired CI only; no p-values or significance fields'}
    def pair(a,b):
        return _oriented_pair(pairs,a,b)
    vj=[r for r in H1_VIDEOS if r in names]
    if vj and imgs:
        b=best_image;h1=[]
        for a in vj:
            z=pair(a,b);ac,bc=subset(a,'C3'),subset(b,'C3')
            item={'status':'pending','reason':'the required complete OOF predictions or controls are not yet available','video':a,'image':b,'comparison':z}
            if ac is None or bc is None:
                h1.append(item);continue
            da=control_comparison(subset(a),ac);db=control_comparison(subset(b),bc)
            if da is not None and db is not None:
                ok=z['delta']>=.05 and z['lo']>0 and z['p_holm']<.05 and da['delta']-db['delta']>=.05
                item.update(status='supported' if ok else ('no_difference' if z['lo']<=0<=z['hi'] else 'not_supported'),
                            shuffle_drop_difference=da['delta']-db['delta'],shuffle_drops={'video':da,'image':db})
                item.pop('reason',None)
            h1.append(item)
        selected=next(z for z in h1 if z['video']==max(vj,key=scores.get))
        decisions['H1']={**selected,'tests':h1,'selection_note':'summary keeps the row with the highest OOF mean in the preregistered V-JEPA set; each of the two V-JEPA rows is tested against the best per-frame row among all *_frame rows; Holm correction jointly over the two H1 and four H2 tests; main-model differences keep three seeds, the C3 drop matches control seed 0 only'}
    h2=[]
    for variant,base in H2_PAIRS:
        z=pair(variant,base)
        if z:
            equivalent=z['lo90']>-.03 and z['hi90']<.03
            status='equivalent' if equivalent else ('superior' if z['delta']>=.03 and z['lo']>0 and z['p_holm']<.05 else 'inconclusive')
            h2.append({'variant':variant,'base':base,'status':status,'comparison':z,'test':'TOST via 90% paired bootstrap CI, equivalence bounds ±.03'})
    if h2:decisions['H2']={'status':'supported' if len(h2)==4 and all(z['status']=='equivalent' for z in h2) else ('not_supported' if any(z['status']=='superior' for z in h2) else 'pending'),'tests':h2}
    h3=[]
    for r in names:
        a,b,c=subset(r,'H3_sigma_t0'),subset(r,'H3_sigma_t255'),subset(r,'H3_sigma_t671')
        if any(x is None for x in (a,b,c)):continue
        low,high=comparison(b,a),comparison(b,c)
        h3.append({'row':r,'low':low,'high':high,'passed':low['delta']>=.03 and high['delta']>=.03 and low['lo']>0 and high['lo']>0})
    if h3:decisions['H3']={'status':'supported' if sum(z['passed'] for z in h3)/len(h3)>=2/3 else 'not_supported','tests':h3,'coverage_note':'only rows with completed OOF at all three fixed sigma levels; rows with unfinished extraction are excluded'}
    h4=[]
    for r in names:
        f=subset(r);test=metric_difference_repeated(f,n_boot=n_boot,device=device)
        delta=test['delta'];passed=delta>=.05 and test['lo']>0
        h4.append({'row':r,'delta':delta,'test':test,'passed':passed,'C8_available':subset(r,'C8') is not None})
    if h4:decisions['H4']={'status':'supported' if sum(z['passed'] and z['C8_available'] for z in h4)/len(h4)>=2/3 else 'not_supported','tests':h4}
    h5=[];h5_samples=[]
    for r in names:
        loco=d[(d.row==r)&(d.dataset=='intphys2')&d.control.astype(str).str.upper().str.startswith('LOCO')]
        if loco.empty:continue
        matched=control_main(subset(r),loco)
        if matched is None:continue
        try:draws=stratified_paired_samples(matched,loco,n_boot=n_boot,device=device)
        except ValueError:continue
        h5_samples.append(draws)
        for law,z in loco.groupby('law'):
            orig=subset(r);orig=orig[orig.law==law]
            cmp=control_comparison(orig,z)
            if cmp is None:continue
            h5.append({'row':r,'law':law,'template_regime':'different_template' if law=='solidity' else 'shared_template','drop':cmp,'loco':evaluate_repeated(z,n_boot=n_boot,device=device)})
    if h5:
        draws=np.mean(h5_samples,axis=0);agg={'delta':float(draws[0]),'lo':float(np.nanquantile(draws[1:],.025)),'hi':float(np.nanquantile(draws[1:],.975)),
            'matched_seeds':sorted(set.intersection(*(set(z['drop']['matched_seeds']) for z in h5))),
            'seed_matching_policy':'restrict_main_to_control_seeds'}
        decisions['H5']={'status':'supported' if agg['delta']>=.1 and agg['lo']>0 else 'not_supported','aggregate':agg,'tests':h5}
    h6=[]
    for r in names:
        c=subset(r,'C3')
        if c is not None:
            z=control_comparison(subset(r),c)
            if z is not None:h6.append({'row':r,'comparison':z,'interpretation':'uses_temporal_order' if z['delta']>=.05 else ('bag_of_frames' if z['delta']<.02 else 'inconclusive')})
    if h6:decisions['H6']={'status':'evaluated','tests':h6,'caution':'head shuffling only tests the readout head; temporal information already encoded by the video backbone is not removed by this control.'}
    h7=[]
    for r in names:
        dev=subset(r,dataset='intphys_dev')
        if dev is not None:
            gap=evaluate_repeated(dev,n_boot=0,device=device)['auroc']-scores[r]
            h7.append({'row':r,'gap':gap,'passed':gap>=.15})
    if h7:decisions['H7']={'status':'evaluated','tests':h7}
    surprise=data[(data.dataset=='intphys2') & data.control.astype(str).str.lower().str.contains('surprise')]
    h8=[]
    for key,z in surprise.groupby(['row','head','control']):
        m=evaluate_repeated(z,n_boot=n_boot,device=device);ci=m['ci']['pair_accuracy']
        h8.append({'row':key[0],'head':key[1],'control':key[2],'pair_accuracy':m['pair_accuracy'],'ci':ci,'passed':ci['lo']<=.5<=ci['hi'],'requires_recheck':m['pair_accuracy']>=.6 and ci['lo']>.5})
    if h8:decisions['H8']={'status':'evaluated','tests':h8}
    return out

def _write_readme(dest,n,pending):
    text=f'''# IntPhys 冻结表征可读性报告

目前完整主表条目：{n}。未完成行：{', '.join(pending) or 'none / no input yet'}。

本研究在 IntPhys2 Main 标签上训练探针，测量可读性，不符合官方零样本协议，不能与 leaderboard 直接比较。Debug 60 段只报告重渲染稳定性。IntPhys dev 与 IntPhys2 分开训练、分别报告。

协议（§14）：冻结5折group划分。每个外层训练折内，先以R0在内层4折筛选全部层×σ×池化（global/grid4），保留前三个组合；再以R2-LSE在这三个组合上选择hidden {{128,256}}×dropout {{0.3,0.5}}，内层选择只用一个seed。R1、R2-topk、R2b、R3继承该外层训练折选出的组合和超参。主结果保留外层seed 0/1/2，对照与LOCO仅seed0；主结果与C3/LOCO配对时仅使用主结果seed0，并在hypotheses.json记录matched_seeds，模型之间与固定σ之间比较仍保留全部三seed。LOCO/C9在各自外层训练折内选择；预处理、epoch和Youden阈值仅在训练折内确定，不共享外层测试标签选模型。主指标AUROC，主头R2；R0/R1/R2-topk/R2b/R3并列。所有logit正方向是不可能，严格VOE以合理性分数-logit计算，随机1/6；其余排序指标随机1/2。CI整组bootstrap 2000次，模型差异配对bootstrap与Holm。

模型间 Holm 仅覆盖六项预注册比较：V-JEPA2/2.1 各自与全部 *_frame 行中最佳逐帧行、Cosmos act/policy 各自与 Cosmos base、WoW/wow_i2v 各自与 Wan base。缺失比较以 p=1 占位，固定六项族；其余模型两两差仅报告估计与配对 CI，不报告 p 或显著性。最佳逐帧行按主头三 seed OOF 均值选取；原有对照与 σ 假设统计保持协议。

时序：R2输入拼接每帧特征与相邻帧差分Δh_t=h_t−h_(t−1)，首帧差分补0；C3先打乱输入序列，再重算差分。R3使用可学习的时间位置编码；R1保持无时序的mean/max/std聚合。

预算回退（§14.1d）：在已有实测超过45分钟的证据时，R0先只筛global，再对前三名补测grid4；后续R2选择、外层五折与三个seed不变。每行是否启用以其metrics.json中config.r0_global_screen_only为准，不能把调度文件名中的分钟数当作实际完成耗时。

表：`table_main.csv`、`table_by_law.csv`、`table_controls.csv`、`table_loco.csv`。冻结假设判定见`hypotheses.json`；缺数据标pending，不能把未跑结果当作随机水平或假设不成立。模型差异<5pp不解读。dev每规律30个四联体只作辅助证据。

待填写：各行实测预算、最优层/σ分布、训练/测试差距、R3注意力定位、Debug稳定性、像素和帧差基线、读出与池化敏感性、失败及缺失行。R4接口已准备，第二遍未经批准不运行。
'''
    p=dest/'README_intphys.md';tmp=p.with_suffix('.tmp');tmp.write_text(text);tmp.replace(p)
