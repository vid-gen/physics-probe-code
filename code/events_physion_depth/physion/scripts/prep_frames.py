"""Frame + target-mask cache for Physion++ (no pickle here; reads mp4/json + meta parquet/npz).
Frames: rint(linspace(0, sfp-1, 32)) of NNNN_img.mp4 (observation truncated before start_frame_for_prediction),
cv2 INTER_AREA square resize 256->384, RGB uint8 (32,384,384,3) -> frames32/<split>/<uid>.npy
Target mask: COCO-RLE from NNNN_id.json at the same 32 frames, native 256x256 -> masks32/<split>/<uid>.npz (bitpacked)
Usage: python -I prep_frames.py <split> <split_root> <data_root> [--workers N] [--uids a,b]"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import rle

NT, RES = 32, 384


def sample_idx(sfp):
    return np.rint(np.linspace(0, sfp - 1, NT)).astype(np.int64)


def read_frames(path, idx):
    cap = cv2.VideoCapture(path)
    want = set(int(i) for i in idx); got = {}; i = 0
    last = int(max(idx))
    while i <= last:
        ok, bgr = cap.read()
        if not ok: break
        if i in want: got[i] = bgr[..., ::-1]
        i += 1
    cap.release()
    missing = sorted(want - set(got))
    if missing: raise RuntimeError(f'{path}: missing frames {missing[:5]}')
    return [got[int(j)] for j in idx]


def one(args):
    rec, split_root, data_root, split = args
    uid = rec['uid']
    fo = os.path.join(data_root, 'frames32', split, uid + '.npy')
    mo = os.path.join(data_root, 'masks32', split, uid + '.npz')
    if os.path.exists(fo) and os.path.exists(mo):
        return dict(uid=uid, skipped=True)
    base = os.path.join(split_root, rec['scenario_dir'], rec['subdir'], rec['num'])
    idx = sample_idx(int(rec['sfp']))
    fr = read_frames(base + '_img.mp4', idx)
    assert fr[0].shape == (256, 256, 3), fr[0].shape
    arr = np.stack([cv2.resize(np.ascontiguousarray(f), (RES, RES), interpolation=cv2.INTER_AREA) for f in fr]).astype(np.uint8)
    jidx = int(rec['target_idx']) if rec['target_idx'] >= 0 else int(rec['n_obj']) + int(rec['target_obi'])
    js = json.load(open(base + '_id.json'))
    masks = np.zeros((NT, 256, 256), bool)
    for t, j in enumerate(idx):
        for m in js.get(f'{int(j):04d}', []):
            if int(m['idx']) == jidx:
                masks[t] = rle.decode(m).astype(bool)
    tc = np.array(json.loads(rec['target_seg_color']), float)
    nz = [t for t in range(NT) if masks[t].any()]
    cdist = margin = float('nan')
    if nz and np.isfinite(tc).all():
        t = nz[-1]
        idf = read_frames(base + '_id.mp4', [int(idx[t])])[0].astype(float)
        mc = idf[masks[t]].mean(0)
        cdist = float(np.abs(mc - tc).sum())
        others = np.load(os.path.join(data_root, 'meta', split, uid + '.npz'))['seg_colors'].astype(float)
        if rec['target_idx'] >= 0: others = np.delete(others, int(rec['target_idx']), 0)
        margin = float(np.abs(mc[None] - others).sum(1).min() - cdist) if len(others) else float('inf')
    os.makedirs(os.path.dirname(fo), exist_ok=True); os.makedirs(os.path.dirname(mo), exist_ok=True)
    tmp = fo + f'.tmp{os.getpid()}.npy'; np.save(tmp, arr); os.replace(tmp, fo)
    tmp = mo + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, packed=np.packbits(masks.reshape(NT, -1), axis=1), shape=np.array(masks.shape), frame_idx=idx, json_idx=jidx)
    os.replace(tmp, mo)
    return dict(uid=uid, skipped=False, mask_nonempty=len(nz), mask_area_mean=float(masks.sum((1, 2)).mean()),
                color_dist=cdist, color_margin=margin, json_idx=jidx)


def load_mask(path):
    z = np.load(path)
    shp = tuple(z['shape']); return np.unpackbits(z['packed'], axis=1)[:, :shp[1] * shp[2]].reshape(shp).astype(bool)


def main():
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument('split'); ap.add_argument('root'); ap.add_argument('data_root')
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--uids', default='')
    a = ap.parse_args()
    cv2.setNumThreads(1)
    df = pd.read_parquet(os.path.join(a.data_root, 'meta', f'{a.split}_meta.parquet'))
    if a.uids: df = df[df.uid.isin(a.uids.split(','))]
    recs = df.to_dict('records')
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, [(r, a.root, a.data_root, a.split) for r in recs], chunksize=2))
    res = pd.DataFrame(out)
    p = os.path.join(a.data_root, 'meta', f'{a.split}_prep_check.parquet')
    if os.path.exists(p) and not a.uids:
        old = pd.read_parquet(p); res = pd.concat([old[~old.uid.isin(res.uid)], res[~res.skipped]]) if 'skipped' in res else res
    if not a.uids: res.to_parquet(p)
    done = res[res.skipped == False] if 'skipped' in res else res
    if len(done):
        print('processed', len(done), 'mask_nonempty<32:', int((done.mask_nonempty < 32).sum()), 'mask_nonempty==0:', int((done.mask_nonempty == 0).sum()),
              'color_dist>25:', int((done.color_dist > 25).sum()), 'color_dist max', float(done.color_dist.max()),
              'color_margin<=0:', int((done.color_margin <= 0).sum()))
    print('total', len(res))

if __name__ == '__main__':
    main()
