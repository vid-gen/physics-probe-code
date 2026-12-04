"""仅改善科学图展示：B/L共享纵轴，并单独显示方向与接触，不改预测或统计。"""
from camera_common import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager

def main():
    font_manager.fontManager.addfont(os.environ.get('CJK_FONT', 'msyh.ttc'))
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    rows=read(ROOT/'results/brief_values.json');rr=[r for r in rows if r['metric']=='r2'];xx=np.arange(len(rr))
    fig,axes=plt.subplots(2,1,figsize=(15,10),sharex=True,sharey=True)
    colors=['#3577ad','#e69635','#479b6c']
    for ax,model in zip(axes,['B','L']):
        for offset,v,name,color in zip([-.25,0,.25],['original']+VIEWS,['原机位','水平转35°','俯视增15°'],colors):
            ax.bar(xx+offset,[r[model][v] for r in rr],.25,label=name,color=color)
        ax.set_ylim(-1.5,1.08);ax.axhline(0,c='gray',lw=.8);ax.set_ylabel('R²（越高越好）');ax.legend(ncol=3,loc='lower left')
        ax.set_title(f'V-JEPA 2.1-{model}：原读取器固定，无新机位训练或校准')
    axes[-1].set_xticks(xx,[r['label'] for r in rr],rotation=42,ha='right')
    fig.suptitle('同一测试轨迹，只改机位｜3套重叠划分的均值（不是独立重复）',fontsize=15)
    fig.tight_layout();fig.savefig(ROOT/'viewpoint_results.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,t in zip(axes[:2],['direction','future_contact']):
        row=next(r for r in rows if r['target']==t)
        for j,m in enumerate(['B','L']):
            ax.plot(np.arange(3),[row[m][v] for v in ['original']+VIEWS],marker='o',label='V-JEPA '+m)
        ax.set_xticks(range(3),['原机位','水平+35°','俯视+15°']);ax.legend();ax.grid(axis='y',alpha=.2)
        if t=='direction':ax.set_ylabel('平均角误差（度，越低越好）');ax.set_title('世界坐标方向：水平转机位后偏差约35°')
        else:ax.set_ylim(.45,1.04);ax.axhline(.5,c='gray',ls='--');ax.set_ylabel('AUROC（排序指标）');ax.set_title('未来碰墙：排序保持，但不等于概率校准')
    data=read(ROOT/'results/comparison.json');ax=axes[2]
    for model in ['B','L']:
        rr=[r for r in data if r['model']==model and r['mode']=='ordered' and r['target']=='future_contact']
        vals=[np.mean([r['original']['balanced_accuracy'] for r in rr])]+[
            np.mean([r['new']['balanced_accuracy'] for r in rr if r['view']==view]) for view in VIEWS]
        ax.plot(range(3),vals,marker='o',label='V-JEPA '+model)
    ax.set_xticks(range(3),['原机位','水平+35°','俯视+15°']);ax.set_ylim(.45,1.04);ax.axhline(.5,c='gray',ls='--')
    ax.set_title('未来碰墙：原0.5阈值下并非始终正确');ax.set_ylabel('平衡准确率（正常前缀）');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'viewpoint_direction_and_contact.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
