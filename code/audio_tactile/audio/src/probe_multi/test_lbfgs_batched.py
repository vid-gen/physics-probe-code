#!/usr/bin/env python
"""test_lbfgs_batched.py -- equivalence of lbfgs_batched (sync-free batched L-BFGS, exact line search)
vs the one-by-one torch LBFGS of run_probe_A.fit_binary / fit_softmax (== probe_fixed.py protocol)
on real W3 layer-10 problems. Reports per problem: objective difference (batched - individual;
<= 0 means the batched solution is at least as good), both gradient max-norms, |d test AUROC| /
|d macro-F1|, and wall times. Writes outputs/results_probe/test_lbfgs_batched_W3.json.
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
for p in (HERE, SRC):
    if p not in sys.path:
        sys.path.insert(0, p)
import common
import pooling as PL
import run_probe_A as R
import lbfgs_batched as LB


def main():
    import torch
    from sklearn.metrics import roc_auc_score, f1_score
    torch.set_num_threads(4)
    R.setup(300)
    log = common.get_logger("test_lbfgs_batched", os.path.join(common.LOGS_DIR, "probe_A_test_lbfgs_batched.log"))
    tokdir = os.path.join(ROOT, "outputs", "tokens", "W3")
    grid = PL.read_grid(tokdir)
    mask_t = torch.from_numpy(np.load(os.path.join(tokdir, "mask.npy"))).to(R.DEV)
    T = R.Tokens(tokdir, 10, mask_t, grid, log)
    probs = [("D0r", 0, 0.01), ("D1r", 1, 0.01), ("D1", 0, 1.0), ("D1", 1, 10.0), ("D2_Glass", 0, 0.1),
             ("D3", 1, 0.1), ("D4_Iron", 0, 0.1), ("D2_Wood", 2, 10.0)]
    groups = {"A1": probs, "A2": probs, "A6": probs, "A3": probs[::2], "A4": probs[1::2], "A5": probs[:4]}
    report = {"layer": 10, "groups": {}}
    for p, pr in groups.items():
        t0 = time.time()
        ref = []
        for sp, s, C in pr:
            tr, te = R.load_pairs(sp, s)
            P = T.get(p, sp, s).to(R.DT)
            Xtr, ytr = R.pair_X(P, tr)
            Xte, yte = R.pair_X(P, te)
            Xtr, Xte = R.standardize(Xtr, Xte)
            w, b, info = R.fit_binary(Xtr, ytr, C)
            pte = torch.sigmoid(Xte @ w + b).cpu().numpy()
            ref.append({"auroc": float(roc_auc_score(yte.cpu().numpy().astype(int), pte)),
                        "loss": info["loss"], "gnorm": info["gnorm"], "n_iter": info["n_iter"]})
            del Xtr, Xte
        t_ind = time.time() - t0
        t0 = time.time()
        G = len(pr)
        D = 2 * T.get(p, pr[0][0], pr[0][1]).shape[1]
        X = torch.empty(G, 20000, D, device=R.DEV, dtype=R.DT)
        Y = torch.empty(G, 20000, device=R.DEV, dtype=R.DT)
        tests = []
        for g, (sp, s, C) in enumerate(pr):
            tr, te = R.load_pairs(sp, s)
            P = T.get(p, sp, s).to(R.DT)
            a, ya = R.pair_X(P, tr)
            c, yc = R.pair_X(P, te)
            a, c = R.standardize(a, c)
            X[g] = a
            Y[g] = ya
            tests.append((c, yc))
            del a
        W, b, infos = LB.fit_binary_lbfgs(X, Y, [C for _, _, C in pr])
        torch.cuda.synchronize()
        t_bat = time.time() - t0
        rows = []
        for g, (sp, s, C) in enumerate(pr):
            c, yc = tests[g]
            pte = torch.sigmoid(c @ W[g] + b[g]).cpu().numpy()
            au = float(roc_auc_score(yc.cpu().numpy().astype(int), pte))
            rows.append({"split": sp, "seed": s, "C": C, "auroc_ind": round(ref[g]["auroc"], 6), "auroc_bat": round(au, 6),
                         "d_auroc": abs(au - ref[g]["auroc"]), "d_loss": infos[g]["loss"] - ref[g]["loss"],
                         "gnorm_ind": ref[g]["gnorm"], "gnorm_bat": infos[g]["gnorm"],
                         "n_iter_ind": ref[g]["n_iter"], "n_iter_bat": infos[g]["n_iter"],
                         "conv_bat": infos[g]["converged"]})
        del X, Y, tests
        torch.cuda.empty_cache()
        report["groups"][p] = {"G": G, "t_individual_s": t_ind, "t_batched_s": t_bat,
                               "max_d_auroc": max(r["d_auroc"] for r in rows),
                               "max_d_loss": max(r["d_loss"] for r in rows),
                               "max_gnorm_bat": max(r["gnorm_bat"] for r in rows), "rows": rows}
        log.info(f"{p}: G={G} t_ind={t_ind:.1f}s t_bat={t_bat:.1f}s max|dAUROC|={report['groups'][p]['max_d_auroc']:.2e} "
                 f"max(dloss)={report['groups'][p]['max_d_loss']:.2e} max gnorm_bat={report['groups'][p]['max_gnorm_bat']:.1e} "
                 f"iters_bat={[r['n_iter_bat'] for r in rows]}")
    df = common.read_manifest(R.MANIFEST)
    y_all = np.array([R.MATS.index(m) for m in df["material"]], dtype=np.int64)
    mc = [("D1", 0, 0.1), ("D1r", 1, 0.01), ("D3", 0, 0.1), ("D1", 2, 10.0), ("D1r", 2, 1.0)]
    for p in ["A2", "A3", "A5"]:
        t0 = time.time()
        ref = []
        for sp, s, C in mc:
            split = R.load_split(sp, s)
            trc, tec = np.array(split["train"]), np.array(split["test"])
            P = T.get(p, sp, s).to(R.DT)
            a, c = R.standardize(P[torch.as_tensor(trc, device=R.DEV)], P[torch.as_tensor(tec, device=R.DEV)])
            Wr, br, info = R.fit_softmax(a, torch.as_tensor(y_all[trc], device=R.DEV), 7, C)
            pred = (c @ Wr.t() + br).argmax(1).cpu().numpy()
            ref.append({"mf1": float(f1_score(y_all[tec], pred, labels=list(range(7)), average="macro", zero_division=0)),
                        "loss": info["loss"], "gnorm": info["gnorm"]})
        t_ind = time.time() - t0
        t0 = time.time()
        Ms, Xl, yl, tests = [], [], [], []
        for sp, s, C in mc:
            split = R.load_split(sp, s)
            trc, tec = np.array(split["train"]), np.array(split["test"])
            P = T.get(p, sp, s).to(R.DT)
            a, c = R.standardize(P[torch.as_tensor(trc, device=R.DEV)], P[torch.as_tensor(tec, device=R.DEV)])
            Xl.append(a); yl.append(torch.as_tensor(y_all[trc], device=R.DEV)); tests.append((c, y_all[tec]))
            Ms.append(len(trc))
        X = torch.zeros(len(mc), max(Ms), Xl[0].shape[1], device=R.DEV, dtype=R.DT)
        Y = torch.zeros(len(mc), max(Ms), device=R.DEV, dtype=torch.long)
        for g in range(len(mc)):
            X[g, :Ms[g]] = Xl[g]
            Y[g, :Ms[g]] = yl[g]
        W, b, infos = LB.fit_softmax_lbfgs(X, Y, 7, [C for _, _, C in mc], Ms)
        torch.cuda.synchronize()
        t_bat = time.time() - t0
        rows = []
        for g, (sp, s, C) in enumerate(mc):
            c, yte = tests[g]
            pred = (c @ W[g].t() + b[g]).argmax(1).cpu().numpy()
            mf1 = float(f1_score(yte, pred, labels=list(range(7)), average="macro", zero_division=0))
            rows.append({"split": sp, "seed": s, "C": C, "mf1_ind": round(ref[g]["mf1"], 6), "mf1_bat": round(mf1, 6),
                         "d_mf1": abs(mf1 - ref[g]["mf1"]), "d_loss": infos[g]["loss"] - ref[g]["loss"],
                         "gnorm_ind": ref[g]["gnorm"], "gnorm_bat": infos[g]["gnorm"], "n_iter_bat": infos[g]["n_iter"]})
        report["groups"][f"mc_{p}"] = {"G": len(mc), "t_individual_s": t_ind, "t_batched_s": t_bat,
                                       "max_d_mf1": max(r["d_mf1"] for r in rows),
                                       "max_d_loss": max(r["d_loss"] for r in rows),
                                       "max_gnorm_bat": max(r["gnorm_bat"] for r in rows), "rows": rows}
        log.info(f"mc {p}: t_ind={t_ind:.1f}s t_bat={t_bat:.1f}s max|dmF1|={report['groups'][f'mc_{p}']['max_d_mf1']:.2e} "
                 f"max(dloss)={report['groups'][f'mc_{p}']['max_d_loss']:.2e} max gnorm_bat={report['groups'][f'mc_{p}']['max_gnorm_bat']:.1e} "
                 f"iters={[r['n_iter_bat'] for r in rows]}")
    json.dump(report, open(os.path.join(ROOT, "outputs", "results_probe", "test_lbfgs_batched_W3.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
