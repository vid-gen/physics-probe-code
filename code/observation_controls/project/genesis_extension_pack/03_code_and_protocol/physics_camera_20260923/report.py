"""从已保存预测复算分数，检查来源与锁定头，再导出中文报告和图。"""
from camera_common import *
from evaluate import number
from collections import Counter
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
BASE=load_module('camera_report_labels',PARENT/'report.py')

def main():
    assert read(ROOT/'results/evaluation_complete.json')['status']=='passed'
    proto=read(ROOT/'protocol.json');
    renders=[];features=0
    for row in records():
        for view in VIEWS:
            ep=ep_path(row,view);m=read(ep/'complete.json');assert m['visibility_passed']
            assert m['no_simulation_step']
            assert m['camera']==row['cameras_new'][view] and m['prefix_frames']==row['prefix_frames']
            assert all(c['rgb_mae']<=.5 and c['mask_iou']>=.995 for c in m['replay_checks'])
            with np.load(ep/'video.npz') as d:
                assert len(d['rgb'])==row['prefix_frames'] and d['target_mask'].sum((1,2)).min()>=35
            renders.append(m)
            for model in ['B','L']:
                with np.load(feature_path(model,row,view)) as d:
                    assert str(d['protocol_sha'])==sha(ROOT/'results'/f'feature_protocol_{model}.json')
                    for key in ['ordered_target','ordered_global','ordered_delta','terminal_target','terminal_delta']:
                        assert d[key].shape==C.MODELS[model][:2] and np.isfinite(d[key]).all()
                features+=1
    comparisons=read(ROOT/'results/comparison.json');assert len(comparisons)==1512
    for r in comparisons:
        path=ROOT/'results/predictions'/r['model']/f"{r['task']}_{r['seed']}_{r['mode']}_{r['view']}"/r['target']/'predictions.npz'
        with np.load(path) as d:
            assert abs(number(d['truth'],d['prediction'],r['target'])-r['new'][r['metric']])<1e-10
            assert abs(number(d['truth'],d['original'],r['target'])-r['original'][r['metric']])<1e-10
    def subset(task,target,model,view,mode='ordered'):
        return [r for r in comparisons if (r['task'],r['target'],r['model'],r['view'],r['mode'])==(task,target,model,view,mode)]
    def means(task,target,model,mode='ordered'):
        out={}
        for view in VIEWS:
            rr=subset(task,target,model,view,mode);assert len(rr)==3
            out['original']=float(np.mean([r['original'][r['metric']] for r in rr]))
            out[view]=float(np.mean([r['new'][r['metric']] for r in rr]))
        return out
    short=[]
    for task,target in BASE.PRIMARY:
        short.append(dict(task=task,target=target,label=BASE.LABELS[target],metric=BASE.key_for(target),
            **{m:means(task,target,m) for m in ['B','L']}))
    dump(ROOT/'results/brief_values.json',short)
    lines=['# 新机位泛化｜冻结V-JEPA B／L与原读取器','',
      '## 一、这次到底测什么','',
      '只改变相机，保持物体、轨迹、时间、标签和已经训练的读取器不变。问题是：在原机位可读取的信息，换个视角后是否仍能用同一读取方法取出？它不是新物体、新物理轨迹或现实世界盲测。没有重新训练或校准，也没有根据新机位分数重选层。','',
      '原机位A作对照；yaw35只把水平机位转35度；elev15只把俯视角增加15度。二者均保持观察中心、相机距离、视场角和世界竖直方向。相机改变不可避免同时改变物体的投影位置、大小及可见表面，本轮不把这些效应进一步分离。','',
      '## 二、数据与防泄露','',
      '复用9.22清理后的分组与测试清单。三个划分的测试并集为730条物理轨迹，两种新机位共1460段观察前缀。每个头仅评价自己原来的测试轨迹；同组参数变体不跨本次划分的开发／测试集合。方向仍使用32个新角度128条测试视频。新机位不是新增独立样本，三个划分也有重叠。','',
      '| 数据任务 | 测试轨迹并集 |','|---|---:|']
    for task,n in Counter(r['task'] for r in records()).items():lines.append(f'| {BASE.ZH[task]} | {n} |')
    lines+=['','## 三、算法与核对','',
      '1. 重放原始保存的位置和姿态，不再积分物理。每条视频检查原机位首、中、末观察帧，确保回放误差不超过预设门槛，再渲染新机位。只保存观察前缀，未来真值从原状态文件读取。',
      '2. B为12层768维，L为24层1024维，冻结官方EMA编码器。与9.22一致，从前缀采32张图；64帧仅为位置编码模板，后半隐藏token不进入编码器。随机更换隐藏未来后特征必须完全不变。',
      '3. 沿用原物体池化；方向沿用后半减前半的目标特征。同时保留全局池化、重复末可见帧两项控制。控制各自使用9.22已锁定的头，不在新机位重新训练。',
      '4. 特征标准化、PCA16、层、正则和线性头全部固定。42个读取目标×3划分×3池化／输入条件×2型号×2新机位，共1512项评分，不是1512个独立检验。',
      '5. 用保存的头重新计算原机位预测，756项都须复现，防止载入预处理错误。按基础条件组做1000次配对重采样；区间条件于原固定头，不包括重训和选层不确定性。','',
      '## 四、主要结果','',
      '下表为3个重叠划分的均值。R²越高越好，0代表相对测试均值没有解释力，负值表示还不如测试均值；另保留训练／开发均值基线。未来接触用AUROC；方向用平均角度误差（度，越低越好）。绝对分数不能直接比较不同物理量。','',
      '| 物理量 | B原机位 | B水平+35° | B俯视+15° | L原机位 | L水平+35° | L俯视+15° |','|---|---:|---:|---:|---:|---:|---:|']
    for r in short:
        lines.append('| '+r['label']+' | '+' | '.join(f"{r[m][v]:.3f}" for m in ['B','L'] for v in ['original']+VIEWS)+' |')
    lines+=['','## 五、每个物理量的跨机位差值区间','',
      '各格为新机位减原机位的95%配对区间，依次对应91801、91802、91803。R²和AUROC差值为负表示下降，方向误差差值为正表示变差。未经多重检验校正，不以某一个区间宣布普适结论。','',
      '| 物理量／型号／机位 | 91801 | 91802 | 91803 |','|---|---|---|---|']
    for task,target in BASE.PRIMARY:
        for m in ['B','L']:
            for v in VIEWS:
                ss=subset(task,target,m,v)
                lines.append(f"| {BASE.LABELS[target]}／{m}／{v} | "+' | '.join(f"[{r['paired_ci95'][0]:+.3f}, {r['paired_ci95'][1]:+.3f}]" for r in ss)+' |')
    lines+=['','## 六、42个目标和静态／全局控制（完整保留）','',
      '每格依次为原机位／水平+35度／俯视+15度。同名物理量在不同任务数据上单独读取；重力与竖直加速度联动，不算独立机制证据。','',
      '| 数据任务／目标／型号 | 正常前缀 | 重复末可见帧 | 全局池化 |','|---|---|---|---|']
    for task,targets in R.TARGETS.items():
        for target in targets:
            for m in ['B','L']:
                cells=[]
                for mode in MODES:
                    vv=means(task,target,m,mode);cells.append('／'.join(f'{vv[v]:.3f}' for v in ['original']+VIEWS))
                lines.append(f"| {BASE.ZH[task]}／{BASE.LABELS.get(target,target)}／{m} | "+' | '.join(cells)+' |')
    lines+=['','## 七、怎样解释，不能怎样解释','',
      '换机位后数值读出下降，说明原读取映射不能直接迁移，不能直接推断编码器丢失或不懂物理。世界坐标的位置、方向和速度分量还涉及坐标系标定；模型没有额外收到相机参数，不能把坐标错位都算作物理规律错误。应单独看质量、摩擦、重力大小、速率等标量。',
      '本轮既不在新机位训练新头，也不做目标视角斜率或截距校准，因此尚不能区分“原头不适用”和“新视角表征缺少可读信息”。这两个后续实验仍有意义，但要单独设计开发／测试，不能直接用此次测试标签校准后冒称零样本泛化。',
      '当前只改变两个机位，场景为简化Genesis对象。目标池化使用真值分割作为特权定位，所以结果不是完全无监督的目标发现。重复末帧可用运动后形成的位置线索，不能一概称为作弊，也不能把其高分当作运动历史必需的证据。',
      '本轮不重新做删除／交换，不把原机位的编辑结论移植到新视角；也不扩展原生关系预测器或新物体，因此这些项继续留白。','',
      '## 八、文件与技术记录','',
      '代码目录：`C:\\<agent>\\Work\\physics_camera_20260923`。`prepare.py`锁清单与头；`render.py`只重放；`extract.py`冻结编码；`evaluate.py`应用已有头；`report.py`复算审计。新数据在 Ubuntu `/home/<original_author>/physical_ai/projects/physics_camera_20260923`，不覆盖旧数据。',
      '先后发现并修正CUDA库进程路径缺失，以及未指定相机up导致累计滚转。后者在模型评分前由原机位像素核对发现；固定世界竖直方向后重新生成。没有放宽任何验收门槛。',
      '详尽数值：`results/comparison.json`；每项原始预测：`results/predictions`；来源与完整性：`results/final_audit.json`。']
    (ROOT/'新机位结果_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    font_manager.fontManager.addfont(os.environ.get('CJK_FONT', 'msyh.ttc'));plt.rcParams['font.family']='Microsoft YaHei';plt.rcParams['axes.unicode_minus']=False
    selected=[r for r in short if r['metric']=='r2'];fig,axes=plt.subplots(2,1,figsize=(14,10),sharex=True)
    xx=np.arange(len(selected))
    for ax,model in zip(axes,['B','L']):
        for offset,v,name in [(-.25,'original','原机位'),(0,'yaw35','水平转35°'),(.25,'elev15','俯视增15°')]:
            ax.bar(xx+offset,[r[model][v] for r in selected],.25,label=name)
        ax.set_ylabel('R²');ax.set_title(f'V-JEPA 2.1-{model}：原读取器固定，不训练／校准');ax.axhline(0,c='gray',lw=.8);ax.legend()
    axes[-1].set_xticks(xx,[r['label'] for r in selected],rotation=42,ha='right');fig.tight_layout();fig.savefig(ROOT/'新机位_主要结果.png',dpi=160);plt.close(fig)
    audit=dict(status='passed',renderings=len(renders),features=features,comparisons=len(comparisons),locked_heads=len(proto['heads']),
        original_prediction_reproductions=read(ROOT/'results/evaluation_complete.json')['original_prediction_reproductions'],
        max_replay_rgb_mae=max(c['rgb_mae'] for r in renders for c in r['replay_checks']),
        min_replay_mask_iou=min(c['mask_iou'] for r in renders for c in r['replay_checks']),
        min_mask_pixels=min(r['min_mask_pixels'] for r in renders),min_border_margin=min(r['min_border_margin'] for r in renders),
        all_sources_unchanged=True,all_heads_unchanged=True,no_fitting=True,
        scripts={p.name:sha(p) for p in ROOT.glob('*.py')})
    dump(ROOT/'results/final_audit.json',audit);print(json.dumps(audit),flush=True)

if __name__=='__main__':main()
