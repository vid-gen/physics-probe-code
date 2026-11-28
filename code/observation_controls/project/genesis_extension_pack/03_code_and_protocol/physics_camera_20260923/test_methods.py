"""在新机位评分之前，用旧缓存测试锁定头重载，不学习新参数。"""
from camera_common import *
from evaluate import predict,pair_ci,number
import ast

def main():
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    counts=0;max_error=0.
    for model in ['B','L']:
        for task in R.TARGETS:
            seed=SEEDS[0];rows=C.task_rows(task,seed);_,_,te=R.split_masks(rows,seed)
            selected=[r for i,r in enumerate(rows) if te[i]]
            for mode in MODES:
                x=C.array(selected,model,R.feature_key(task,mode))
                for target in R.TARGETS[task]:
                    path=C.result_dir(model,task,seed,mode)/target;s=read(path/'summary.json')
                    with np.load(path/'locked_head.npz') as d:h={k:d[k] for k in d.files}
                    with np.load(path/'predictions.npz') as d:old=d['prediction'][te]
                    p=predict(x[:,s['setting']['layer']-1],h)
                    error=float(np.max(abs(p-old)));max_error=max(max_error,error)
                    assert np.allclose(p,old,rtol=1e-10,atol=1e-10),(model,task,target,mode,error)
                    counts+=1
    y=np.arange(8,dtype=float);g=np.repeat(np.arange(4),2)
    assert pair_ci(y,y,y,g,'force',7)==[0.,0.]
    assert number(y,y,'force')==1.
    out=dict(status='passed',old_head_reloads=counts,max_prediction_error=max_error,syntax_checked=True,bootstrap_identity_checked=True)
    dump(ROOT/'results/method_tests.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
