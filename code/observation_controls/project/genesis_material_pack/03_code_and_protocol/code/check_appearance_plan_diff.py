"""Compare locked simulation plans; only approved metal appearance keys may change."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--before',required=True);p.add_argument('--after',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    old=json.loads(Path(a.before).read_text());new=json.loads(Path(a.after).read_text())
    appearance={'surface','color_rgb','candidate_id','candidate_index','appearance_selection_status'}
    changes=[];fail=[];counts=Counter()
    if len(old)!=len(new):fail.append('row count changed')
    for i,(x,y) in enumerate(zip(old,new)):
        for key in sorted(set(x)|set(y)):
            xb=json.dumps(x.get(key),sort_keys=True,separators=(',',':')).encode();yb=json.dumps(y.get(key),sort_keys=True,separators=(',',':')).encode()
            if xb==yb and (key in x)==(key in y):continue
            allowed=(key in appearance or key.startswith('texture_')) and (x['material']=='metal' or key=='appearance_selection_status')
            change=dict(row=i,trajectory_id=x['trajectory_id'],field=key,allowed=allowed,before=x.get(key),after=y.get(key));changes.append(change);counts[key]+=1
            if not allowed:fail.append(change)
    result=dict(passed=not fail,rows_before=len(old),rows_after=len(new),unchanged_nonappearance_fields=not fail,order_preserved=[r['trajectory_id'] for r in old]==[r['trajectory_id'] for r in new],comparison='Every row and key compared as canonical JSON bytes, including physics, IDs, cameras, seed and splits; only metal appearance fields plus selection status allowed',before_sha256=hashlib.sha256(Path(a.before).read_bytes()).hexdigest(),after_sha256=hashlib.sha256(Path(a.after).read_bytes()).hexdigest(),changed_fields=dict(counts),changes=changes,failures=fail)
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['changes','failures']}));assert result['passed']
if __name__=='__main__':main()
