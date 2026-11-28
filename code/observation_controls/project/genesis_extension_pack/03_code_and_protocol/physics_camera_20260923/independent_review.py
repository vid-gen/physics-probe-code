"""收尾独立复算：不用本轮number函数，直接用sklearn检查保存的测试预测。"""
from camera_common import *
from sklearn.metrics import r2_score,mean_absolute_error,roc_auc_score,balanced_accuracy_score,log_loss
from scipy.stats import spearmanr

def main():
    rows=read(ROOT/'results/comparison.json');checked=[];contact=[];mass=[]
    for r in rows:
        if r['task'] not in ['mass','friction','direction','contact']:continue
        out=ROOT/'results/predictions'/r['model']/f"{r['task']}_{r['seed']}_{r['mode']}_{r['view']}"/r['target']
        with np.load(out/'predictions.npz') as d:y=d['truth'];p=d['prediction'];a=d['original'];ids=d['episode_id'];groups=d['group']
        if r['target']=='direction':
            delta=(np.arctan2(p[:,1],p[:,0])-np.arctan2(y[:,1],y[:,0])+np.pi)%(2*np.pi)-np.pi
            score=float(np.rad2deg(abs(delta)).mean())
        elif r['target']=='future_contact':
            score=roc_auc_score(y,p)
            contact.append(dict(model=r['model'],mode=r['mode'],view=r['view'],seed=r['seed'],
                auroc=float(score),balanced_accuracy=float(balanced_accuracy_score(y,p>=.5)),
                logloss=float(log_loss(y,p)),min_prob=float(p.min()),max_prob=float(p.max()),groups=len(set(groups)),samples=len(y)))
        else:score=r2_score(y,p)
        assert np.isclose(score,r['new'][r['metric']],atol=1e-9,rtol=1e-9)
        checked.append(dict(task=r['task'],target=r['target'],model=r['model'],mode=r['mode'],view=r['view'],seed=r['seed']))
        if r['task']=='mass' and r['target']=='mass_log10' and r['mode']=='ordered':
            mass.append(dict(model=r['model'],view=r['view'],seed=r['seed'],r2=float(score),
                mae=float(mean_absolute_error(y,p)),spearman=float(spearmanr(y,p).statistic),samples=len(y),groups=len(set(groups))))
    summary=dict(status='passed',independently_recomputed=len(checked),mass=mass,contact=contact,
        no_calibration=True,no_new_head=True,script_sha=sha(__file__))
    dump(ROOT/'results/independent_review.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
