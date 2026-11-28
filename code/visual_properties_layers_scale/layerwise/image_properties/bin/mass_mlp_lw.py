"""ABO mass136 MLP-head readout, batched on GPU, for many layers (paper_runs_20261106_layerwise).

Protocol = frozen v1 MLP-head protocol (mass_probe.experiments.abo_mass_mlp_head + probes.mlp_head.fit_mlp_head):
  head Linear(D,h)-GELU-Dropout(p)-Linear(h,h)-GELU-Dropout(p)-Linear(h,1); grid h{256,1024} x p{0,0.3} x wd{1e-4,1e-2},
  seeds {0,1,2}; AdamW lr 1e-3 cosine (per epoch, T_max 300) to 1e-5, batch 128, <=300 epochs, early stopping patience 30
  on val MAE_log2 (min_delta 1e-6, restore best epoch), L1 loss, grad-clip 1.0 (per net), train-only StandardScaler per fold;
  per fold the combo with the lowest seed-averaged best-val MAE is selected (canonical order breaks ties); test prediction =
  3-seed ensemble of that combo.  Folds = in-domain hash split (train/val/test of the manifest) + 49 LOCO folds
  (categories with >=15 images; train/val = group-hash buckets <90 / >=90 of the other categories) -- built by the frozen
  abo_mass_mlp_head._build_folds.
Implementation difference (not protocol): all (fold, combo, seed) nets of one hidden size are trained simultaneously
  with batched matmuls and a hand-written AdamW (same update rule as torch.optim.AdamW, per-net masked steps), instead of
  one nn.Module at a time.  Init = the same torch.manual_seed(seed) nn.Sequential init as v1; mini-batch order = the same
  numpy default_rng(seed).permutation per epoch as v1.  Only dropout masks and float summation order differ.

usage: python mass_mlp_lw.py --model M --keys K1,K2 [--folds all|in_domain] [--out-root ...]
Outputs per key: <out-root>/<model>/mlp/<key>/{metrics.json, folds.csv, hyper.csv, predictions.parquet, DONE}
           heads: <heads-root>/<model>/heads/mass_mlp/<key>/fold_<condition>.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
T2 = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise"
sys.path.insert(0, str(C / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))

import numpy as np
import torch

H_GRID = (256, 1024)
P_GRID = (0.0, 0.3)
WD_GRID = (1.0e-4, 1.0e-2)
SEEDS = (0, 1, 2)
LR, LR_MIN, BS, EPOCHS, PATIENCE, CLIP, MIN_DELTA = 1e-3, 1e-5, 128, 300, 30, 1.0, 1e-6
B1, B2, EPS = 0.9, 0.999, 1e-8


def combos():
    return [(h, p, wd) for h in H_GRID for p in P_GRID for wd in WD_GRID]


def init_params(D: int, h: int, seed: int):
    """Exactly v1 _build_module init (torch.manual_seed(seed) then nn.Sequential construction on CPU)."""
    from torch import nn
    torch.manual_seed(int(seed))
    m = nn.Sequential(nn.Linear(D, h), nn.GELU(), nn.Dropout(0.0), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.0),
                      nn.Linear(h, 1))
    return [m[0].weight.detach().t().contiguous(), m[0].bias.detach().clone(),
            m[3].weight.detach().t().contiguous(), m[3].bias.detach().clone(),
            m[6].weight.detach().t().contiguous(), m[6].bias.detach().clone()]


def forward(P, x, drop_p=None, train=False):
    W1, b1, W2, b2, W3, b3 = P
    z = torch.baddbmm(b1[:, None, :], x, W1)
    z = torch.nn.functional.gelu(z)
    if train and drop_p is not None:
        keep = 1.0 - drop_p
        z = z * (torch.rand_like(z) < keep[:, None, None]).to(z.dtype) / keep[:, None, None]
    z = torch.baddbmm(b2[:, None, :], z, W2)
    z = torch.nn.functional.gelu(z)
    if train and drop_p is not None:
        keep = 1.0 - drop_p
        z = z * (torch.rand_like(z) < keep[:, None, None]).to(z.dtype) / keep[:, None, None]
    return torch.baddbmm(b3[:, None, :], z, W3)[..., 0]


def train_group(Xs, y32, y64, folds, nets, h, dev, log):
    """Xs: [F,N,D] fp32 standardized per fold; nets: list of (fold_i, p, wd, seed).
    returns per net: best_val_mae, best_epoch, best params (list of tensors, net dim first)."""
    n = len(nets)
    D = Xs.shape[2]
    fi = torch.tensor([a[0] for a in nets], device=dev)
    p_t = torch.tensor([a[1] for a in nets], device=dev, dtype=torch.float32)
    wd_t = torch.tensor([a[2] for a in nets], device=dev, dtype=torch.float32)
    any_drop = bool((p_t > 0).any())
    inits = {s: init_params(D, h, s) for s in sorted({a[3] for a in nets})}
    P = [torch.stack([inits[a[3]][k] for a in nets]).to(dev) for k in range(6)]
    for t in P:
        t.requires_grad_(True)
    M1 = [torch.zeros_like(t) for t in P]
    M2 = [torch.zeros_like(t) for t in P]
    best = [t.detach().clone() for t in P]
    steps_taken = torch.zeros(n, device=dev)
    ntr = np.array([folds[a[0]].train_pos.size for a in nets])
    bsz = np.minimum(BS, ntr)
    nsteps = np.ceil(ntr / bsz).astype(int)
    smax = int(nsteps.max())
    nsteps_t = torch.tensor(nsteps, device=dev)
    vmax = max(folds[a[0]].val_pos.size for a in nets)
    vidx = np.zeros((n, vmax), np.int64)
    vmask = np.zeros((n, vmax), np.float64)
    for j, a in enumerate(nets):
        v = folds[a[0]].val_pos
        vidx[j, :v.size] = v
        vmask[j, :v.size] = 1.0
    vidx_t = torch.tensor(vidx, device=dev)
    vmask_t = torch.tensor(vmask, device=dev)
    vcount = vmask_t.sum(1)
    yv64 = y64[vidx_t]
    best_mae = torch.full((n,), float("inf"), device=dev, dtype=torch.float64)
    best_ep = torch.full((n,), -1, device=dev, dtype=torch.long)
    noimp = torch.zeros(n, device=dev, dtype=torch.long)
    stopped = torch.zeros(n, device=dev, dtype=torch.bool)
    rngs = {}
    for a in nets:
        k = (a[0], a[3])
        if k not in rngs:
            rngs[k] = np.random.default_rng(int(a[3]))
    t0 = time.time()
    for ep in range(EPOCHS):
        if bool(stopped.all()):
            break
        lr = LR_MIN + (LR - LR_MIN) * (1 + math.cos(math.pi * ep / EPOCHS)) / 2
        perms = {}
        for (f, s), r in rngs.items():
            perms[(f, s)] = folds[f].train_pos[r.permutation(folds[f].train_pos.size)]
        bidx = np.zeros((n, smax, BS), np.int64)
        bw = np.zeros((n, smax, BS), np.float32)
        for j, a in enumerate(nets):
            pr = perms[(a[0], a[3])]
            b = int(bsz[j])
            for s in range(nsteps[j]):
                chunk = pr[s * b:(s + 1) * b]
                bidx[j, s, :chunk.size] = chunk
                bw[j, s, :chunk.size] = 1.0 / chunk.size
        bidx_t = torch.tensor(bidx, device=dev)
        bw_t = torch.tensor(bw, device=dev)
        for s in range(smax):
            active = (nsteps_t > s) & (~stopped)
            if not bool(active.any()):
                continue
            idx = bidx_t[:, s]
            x = Xs[fi[:, None], idx]
            out = forward(P, x, p_t if any_drop else None, train=True)
            loss = ((out - y32[idx]).abs() * bw_t[:, s]).sum()
            grads = torch.autograd.grad(loss, P)
            with torch.no_grad():
                gn2 = sum(g.reshape(n, -1).pow(2).sum(1) for g in grads)
                coef = torch.clamp(CLIP / (gn2.sqrt() + 1e-6), max=1.0)
                af = active.float()
                steps_taken += af
                bc1 = 1 - B1 ** torch.clamp(steps_taken, min=1)
                bc2 = 1 - B2 ** torch.clamp(steps_taken, min=1)
                for k, (prm, g) in enumerate(zip(P, grads)):
                    shp = (n,) + (1,) * (prm.dim() - 1)
                    a_ = af.view(shp)
                    g = g * coef.view(shp)
                    prm.mul_(1 - a_ * lr * wd_t.view(shp))
                    M1[k].copy_(torch.where(a_ > 0, B1 * M1[k] + (1 - B1) * g, M1[k]))
                    M2[k].copy_(torch.where(a_ > 0, B2 * M2[k] + (1 - B2) * g * g, M2[k]))
                    denom = (M2[k].sqrt() / bc2.sqrt().view(shp)) + EPS
                    prm.sub_(a_ * (lr / bc1.view(shp)) * M1[k] / denom)
        with torch.no_grad():
            xv = Xs[fi[:, None], vidx_t]
            pv = forward(P, xv).double()
            mae = ((pv - yv64).abs() * vmask_t).sum(1) / vcount
            live = ~stopped
            imp = live & (mae < best_mae - MIN_DELTA)
            best_mae = torch.where(imp, mae, best_mae)
            best_ep = torch.where(imp, torch.full_like(best_ep, ep), best_ep)
            noimp = torch.where(imp, torch.zeros_like(noimp), torch.where(live, noimp + 1, noimp))
            for k in range(6):
                shp = (n,) + (1,) * (P[k].dim() - 1)
                best[k].copy_(torch.where(imp.view(shp), P[k].detach(), best[k]))
            stopped = stopped | (noimp >= PATIENCE)
        if ep % 50 == 0:
            log(f"    h={h} nets={n} ep={ep} live={int((~stopped).sum())} {time.time() - t0:.0f}s")
    return best_mae.cpu().numpy(), best_ep.cpu().numpy(), best


def predict(Pb, Xs, fi_list, pos_list, dev):
    out = []
    with torch.no_grad():
        for j, (f, pos) in enumerate(zip(fi_list, pos_list)):
            Pj = [t[j:j + 1] for t in Pb]
            x = Xs[f][torch.as_tensor(pos, device=dev)][None]
            out.append(forward(Pj, x)[0].double().cpu().numpy())
    return out


def run_key(model, key, store, valid, x_all_fn, folds, out_dir: Path, heads_dir: Path, dev, chunk_folds, log):
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    if (out_dir / "DONE").is_file():
        log(f"[{model} {key}] DONE exists, skip")
        return
    t0 = time.time()
    x_all = x_all_fn(key)
    y64n = valid["target_log2_mass"].to_numpy(np.float64)
    F = len(folds)
    D = x_all.shape[1]
    scalers = []
    Xs = torch.empty((F, x_all.shape[0], D), dtype=torch.float32, device=dev)
    for f, fd in enumerate(folds):
        sc = StandardScaler().fit(x_all[fd.train_pos])
        scalers.append(sc)
        Xs[f] = torch.from_numpy(sc.transform(x_all).astype(np.float32))
    y32 = torch.tensor(y64n.astype(np.float32), device=dev)
    y64 = torch.tensor(y64n, device=dev)
    cmb = combos()
    fold_rows, hyper_rows, pred_frames = [], [], []
    heads_dir.mkdir(parents=True, exist_ok=True)
    for c0 in range(0, F, chunk_folds):
        fs = list(range(c0, min(F, c0 + chunk_folds)))
        res = {}
        prm = {}
        for h in H_GRID:
            nets = [(f, p, wd, s) for f in fs for (hh, p, wd) in cmb if hh == h for s in SEEDS]
            bm, be, Pb = train_group(Xs, y32, y64, folds, nets, h, dev, log)
            preds = predict(Pb, Xs, [a[0] for a in nets], [folds[a[0]].test_pos for a in nets], dev)
            for j, a in enumerate(nets):
                ci = cmb.index((h, a[1], a[2]))
                res[(a[0], ci, a[3])] = (float(bm[j]), int(be[j]), preds[j])
                prm[(a[0], ci, a[3])] = j
            Pcpu = [t.detach().cpu() for t in Pb]
            for k_, j in list(prm.items()):
                if isinstance(j, int) and cmb[k_[1]][0] == h:
                    prm[k_] = [t[j] for t in Pcpu]
            del Pb
            torch.cuda.empty_cache()
            log(f"  [{model} {key}] h={h} folds {fs[0]}-{fs[-1]} done {time.time() - t0:.0f}s")
        for f in fs:
            fd = folds[f]
            vm = []
            for ci, (h, p, wd) in enumerate(cmb):
                maes = [res[(f, ci, s)][0] for s in SEEDS]
                eps_ = [res[(f, ci, s)][1] for s in SEEDS]
                vm.append(float(np.mean(maes)))
                hyper_rows.append({"model": model, "key": key, "protocol": fd.protocol, "condition": fd.condition,
                                   "h": h, "p": p, "wd": wd, "val_mae_log2_mean": float(np.mean(maes)),
                                   "val_mae_log2_std": float(np.std(maes, ddof=1)),
                                   "best_epoch_mean": float(np.mean(eps_)), "selected": False})
            sel = int(np.argmin(np.array(vm)))
            hyper_rows[-len(cmb) + sel]["selected"] = True
            h, p, wd = cmb[sel]
            sp = [res[(f, sel, s)][2] for s in SEEDS]
            ens = np.mean(np.stack(sp), 0)
            te = valid.iloc[fd.test_pos]
            gt = te["target_log2_mass"].to_numpy(np.float64)
            const = float(np.mean(y64n[fd.train_pos]))
            pred_frames.append(pd.DataFrame({
                "protocol": fd.protocol, "condition": fd.condition, "row_id": te["row_id"].to_numpy(),
                "product_type": te["product_type"].astype(str).to_numpy(), "gt_log2": gt, "pred_log2": ens,
                "pred_s0": sp[0], "pred_s1": sp[1], "pred_s2": sp[2], "const_pred": const, "h": h, "p": p, "wd": wd}))
            fold_rows.append({"model": model, "key": key, "protocol": fd.protocol, "condition": fd.condition,
                              "n_train": int(fd.train_pos.size), "n_val": int(fd.val_pos.size),
                              "n_test": int(fd.test_pos.size), "h": h, "p": p, "wd": wd, "val_mae_log2": vm[sel],
                              "test_mae_log2": float(np.mean(np.abs(ens - gt))),
                              "best_epochs": "/".join(str(res[(f, sel, s)][1]) for s in SEEDS)})
            sd = []
            for s in SEEDS:
                W1, b1, W2, b2, W3, b3 = prm[(f, sel, s)]
                sd.append({"0.weight": W1.t().contiguous(), "0.bias": b1.clone(), "3.weight": W2.t().contiguous(),
                           "3.bias": b2.clone(), "6.weight": W3.t().contiguous(), "6.bias": b3.clone()})
            sc = scalers[f]
            torch.save({"model": model, "key": key, "layer_numbering": "1-based block index (key name)",
                        "protocol": fd.protocol, "condition": fd.condition, "h": h, "p": p, "wd": wd,
                        "seeds": list(SEEDS), "scaler_mean": sc.mean_, "scale": sc.scale_, "state_dicts": sd,
                        "arch": "Linear(D,h)-GELU-Dropout-Linear(h,h)-GELU-Dropout-Linear(h,1); input=(x-mean)/scale; "
                                "pred log2 kg = mean over 3 seeds", "rep": "target_mask"},
                       heads_dir / f"fold_{fd.condition}.pt")
        del res, prm
    pdf = pd.concat(pred_frames, ignore_index=True)
    fdf = pd.DataFrame(fold_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf.to_parquet(out_dir / "predictions.parquet", index=False)
    fdf.to_csv(out_dir / "folds.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(out_dir / "hyper.csv", index=False)
    met = {"model": model, "key": key, "D": int(D), "n_valid": int(len(valid)), "seconds": round(time.time() - t0, 1)}
    for prot in ("in_domain_test", "loco"):
        m = pdf["protocol"] == prot
        if m.any():
            met[prot] = {"mae_log2": float(np.mean(np.abs(pdf.loc[m, "pred_log2"] - pdf.loc[m, "gt_log2"]))),
                         "const_mae_log2": float(np.mean(np.abs(pdf.loc[m, "const_pred"] - pdf.loc[m, "gt_log2"]))),
                         "n": int(m.sum()), "n_folds": int(pdf.loc[m, "condition"].nunique())}
    ind = fdf[fdf["protocol"] == "in_domain_test"]
    met["val_mae_log2_in_domain"] = float(ind["val_mae_log2"].iloc[0]) if len(ind) else None
    (out_dir / "metrics.json").write_text(json.dumps(met, indent=1))
    (out_dir / "DONE").write_text(time.strftime("%F %T"))
    log(f"[{model} {key}] in-domain {met.get('in_domain_test', {}).get('mae_log2')} loco {met.get('loco', {}).get('mae_log2')} "
        f"val {met['val_mae_log2_in_domain']} {met['seconds']}s peak_alloc {torch.cuda.max_memory_allocated(dev) / 2**30:.2f}GiB "
        f"peak_reserved {torch.cuda.max_memory_reserved(dev) / 2**30:.2f}GiB")
    del Xs
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--features-root", default=str(T2 / "features"))
    ap.add_argument("--out-root", default=str(T2 / "results/abo_mass"))
    ap.add_argument("--folds", default="all", choices=("all", "in_domain"))
    ap.add_argument("--chunk-folds", type=int, default=0, help="folds per batched group (0 = auto by memory)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subdir", default=None, help="default mlp (in_domain) / mlp_full (all folds)")
    a = ap.parse_args()
    sub = a.subdir or ("mlp_full" if a.folds == "all" else "mlp")
    import pandas as pd
    from mass_probe.data.abo_manifest import load_manifest
    from mass_probe.v2_fair.readout.stores import MassStore
    import mass_probe.experiments.abo_mass_mlp_head as MH

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    cfg = MH.AboMlpHeadConfig(model=a.model, store_path="", layer="")
    manifest = load_manifest(C / cfg.manifest_path)
    valid = manifest[manifest["valid"]].sort_values("row_id", kind="stable").reset_index(drop=True)
    folds, held = MH._build_folds(valid, cfg)
    if a.folds == "in_domain":
        folds = folds[:1]
    ms = MassStore.open(a.model, Path(a.features_root) / "mass136" / a.model)
    rows = valid["row_id"].to_numpy(np.int64)
    log(f"model={a.model} valid={len(valid)} folds={len(folds)} (LOCO {len(held)}) rep={ms.representation} keys={a.keys}")
    for key in a.keys.split(","):
        if key not in ms.keys:
            raise SystemExit(f"key {key} not in store {ms.keys}")
        D = int(ms.load(key, rows[:1]).shape[1])
        pn = 1024 * (D + 1024) + 3 * 1024 + 1
        bud = float(os.environ.get("MLP_GPU_BUDGET_GB", "6")) * 1e9
        cf = a.chunk_folds or max(1, min(len(folds), int(bud // (12 * pn * 4 * 10))))
        run_key(a.model, key, ms, valid, lambda k: ms.load(k, rows).astype(np.float32), folds,
                Path(a.out_root) / a.model / sub / key, Path(a.out_root) / a.model / "heads" / ("mass_" + sub) / key,
                dev, cf, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
