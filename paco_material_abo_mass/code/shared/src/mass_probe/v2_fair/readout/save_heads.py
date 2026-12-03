"""Readout-head saving side channel (features are deleted after a run; only the readout heads are kept).

Records only, without changing the numerical path: inside the process it wraps the fitting functions on the frozen
readout call chain and saves the fit results they **return** (or the return values of the library functions they call
internally) as-is; the wrapped functions run normally and return unchanged, so predictions are bit-identical to runs
without the switch (validated in heads_validation.json).

Switch: environment variable ``V2F_SAVE_HEADS=<dir>`` (= heads/<experiment> of the release); enable with
``from mass_probe.v2_fair.readout import save_heads; save_heads.install_from_env()`` (already called by run_frozen.py).
Output: ``<dir>/<model>/<key>[/<rep label>]/head.npz + head.json``.

Covered readouts (one-to-one with the frozen code):
* single-frame mass (readout/mass.py run_mass_key): in-domain + each leave-one-category-out fold's StandardScaler(mean, scale)
  + ridge(coef, intercept, alpha), fold order = the fold_alphas order of run_summary.json; prediction =
  ((float32(X) - mean)/scale) @ coef + intercept (fp64).
* material (readout/material.py evaluate_key, only the final readout with keep_predictions=True is recorded): for each
  split (S1, S2_f0..f3, S3) x
  - R3: l2 -> PCA whitening (mean, comps, scale) -> LDA (xbar, scalings) -> l2 -> cosine >= threshold;
  - R1: pair features [|a-b|, a*b] (float32) -> StandardScaler(mean, scale) -> logistic regression (w, b, C), sigmoid >= 0.5;
  - R0: cosine of l2-normalised raw features >= threshold.
* spins (experiments/abo_spins_readout.py run_spins_key, via spins/readout.py): in-domain + ridge of each
  leave-one-category-out fold, same as mass.
Replay: the ``replay_*`` functions (forward on the saved parameters with the same library functions as the frozen code).
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_TLS = threading.local()
_INSTALLED: Dict[str, Any] = {}


def _np(t) -> np.ndarray:
    try:
        import torch

        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(t)


def _write(d: Path, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "head.npz.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, d / "head.npz")
    (d / "head.json").write_text(json.dumps(meta, indent=1, default=str, ensure_ascii=False), encoding="utf-8")


def _ridge_arrays(fits: List[Any], names: List[str]) -> Dict[str, np.ndarray]:
    if len(fits) != len(names):
        raise RuntimeError(f"save_heads: {len(fits)} fits vs {len(names)} fold names")
    est = [f.estimator for f in fits]
    for e in est:
        if not hasattr(e, "coef_") or not hasattr(e, "scale_"):
            raise RuntimeError(f"save_heads: not a TorchRidgeModel ({type(e).__name__}) -- ridge must use the GPU/torch exact-solution path")
    return {"fold_names": np.asarray(names), "mean": np.stack([_np(e.mean_) for e in est]).astype(np.float64),
            "scale": np.stack([_np(e.scale_) for e in est]).astype(np.float64),
            "coef": np.stack([_np(e.coef_) for e in est]).astype(np.float64),
            "intercept": np.asarray([e.intercept_ for e in est], np.float64),
            "alpha": np.asarray([f.hyperparameter for f in fits], np.float64)}


RIDGE_RULE = "pred_log2 = ((float32(X) - mean) / scale) @ coef + intercept  (fp64; X = pooled feature of the selected key)"


def _install_mass(root: Path) -> None:
    from . import mass as MS
    from . import pipeline as PL

    orig_fit, orig_key = MS._fit, PL.run_mass_key

    def fit(X, y, tr, va, device, backend="gpu"):
        f = orig_fit(X, y, tr, va, device, backend)
        rec = getattr(_TLS, "mass", None)
        if rec is not None:
            rec.append(f)
        return f

    def run_mass_key(X, ctx, model, key, device="cuda", with_loco=True, backend="gpu"):
        _TLS.mass = []
        try:
            res = orig_key(X, ctx, model, key, device=device, with_loco=with_loco, backend=backend)
            fits = _TLS.mass
        finally:
            _TLS.mass = None
        if with_loco and backend == "gpu":
            names = list(res["fold_alphas"])
            arr = _ridge_arrays(fits, names)
            arr["train_rows_in_domain"] = np.asarray(ctx.splits["train"], np.int64)
            _write(root / model / key, arr, {
                "experiment": "single_frame_mass (mass136, v2_fair)", "model": model, "key": key,
                "representation": "target_mask", "label": "target_log2_mass", "rule": RIDGE_RULE,
                "n_features": int(X.shape[1]), "folds": names, "val_mae_log2_in_domain": res["val_mae_log2"],
                "alpha_grid_tie_rule": "val MAE_log2, ties -> larger alpha", "readout_code": "mass_probe.v2_fair.readout.mass.run_mass_key"})
        return res

    MS._fit = fit
    PL.run_mass_key = run_mass_key


def _install_material(root: Path) -> None:
    from . import material as MT

    o_pca, o_lda, o_ss, o_lg = MT.fit_pca_whiten, MT.fit_lda_svd, MT.fit_standard_scaler_t, MT.fit_logistic_gpu
    o_eval = MT.evaluate_key
    o_fitters = dict(MT.FITTERS)

    def cap():
        return getattr(_TLS, "mat", None)

    def pca(X, n, random_state=0):
        out = o_pca(X, n, random_state=random_state)
        if cap() is not None:
            _TLS.cur["pca"] = out
        return out

    def lda(X, y, nc, nl, *a, **k):
        out = o_lda(X, y, nc, nl, *a, **k)
        if cap() is not None:
            _TLS.cur["lda"] = out
        return out

    def ss(Z):
        out = o_ss(Z)
        if cap() is not None:
            _TLS.cur["ss"] = out
        return out

    def lg(X, y, C, beta=None, *a, **k):
        out = o_lg(X, y, C, beta, *a, **k)
        if cap() is not None:
            _TLS.cur.setdefault("lg", []).append((float(C), out[0].detach().clone()))
        return out

    def wrap(name):
        def f(Ft, F32, sd):
            _TLS.cur = {}
            ro = o_fitters[name](Ft, F32, sd)
            rec = cap()
            if rec is not None:
                c, h = _TLS.cur, {"threshold": np.float64(ro.threshold)}
                if name == "R3":
                    mean, comps, scale, solver = c["pca"]
                    xbar, scal = c["lda"]
                    h.update(pca_mean=_np(mean), pca_comps=_np(comps), pca_scale=_np(scale), lda_xbar=_np(xbar),
                             lda_scalings=_np(scal))
                elif name == "R1":
                    mean, scale = c["ss"]
                    beta = [b for C, b in c["lg"] if C == ro.C]
                    if len(beta) != 1:
                        raise RuntimeError(f"save_heads R1: C={ro.C} matches {len(beta)} solutions")
                    b = _np(beta[0])
                    h.update(scaler_mean=_np(mean), scaler_scale=_np(scale), w=b[:-1], b=np.float64(b[-1]), C=np.float64(ro.C))
                rec[(sd.name, name)] = h
            _TLS.cur = {}
            return ro
        return f

    def evaluate_key(F, ctx, model, key, readouts=("R3",), splits=MT.SPLITS, keep_predictions=False, device="cuda",
                     check_rows=None):
        if not keep_predictions:
            return o_eval(F, ctx, model, key, readouts=readouts, splits=splits, keep_predictions=False, device=device,
                          check_rows=check_rows)
        _TLS.mat = {}
        try:
            res = o_eval(F, ctx, model, key, readouts=readouts, splits=splits, keep_predictions=True, device=device,
                         check_rows=check_rows)
            rec = _TLS.mat
        finally:
            _TLS.mat = None
        arrays, index = {}, []
        for (split, ro), h in rec.items():
            for k, v in h.items():
                arrays[f"{split}__{ro}__{k}"] = np.asarray(v)
            index.append({"split": split, "readout": ro, "params": sorted(h)})
        exp = os.environ.get("V2F_SAVE_HEADS_TAG", f"material_{ctx.ds}")
        _write(root / model / key, arrays, {
            "experiment": exp, "dataset": ctx.ds, "model": model, "key": key, "representation": "meanpool",
            "n_features": int(F.shape[1]), "entries": index,
            "rules": {"R3": "s = cos(l2(pca_transform(l2(x)) - lda_xbar) @ lda_scalings) for pair (a,b); same if s >= threshold; "
                            "pca_transform(X) = (X @ comps.T - mean @ comps.T) / scale (readout_gpu.pca_transform)",
                      "R1": "z = standard_scale_t([|a-b|, a*b] float32, scaler_mean, scaler_scale); p = sigmoid(z @ w + b); same if p >= 0.5",
                      "R0": "s = cos(l2(a), l2(b)); same if s >= threshold"},
            "l2_eps": float(__import__("mass_probe.material_pair.readout_gpu", fromlist=["L2_EPS"]).L2_EPS),
            "readout_code": "mass_probe.v2_fair.readout.material.evaluate_key (fit_r3 / fit_r1 / fit_r0)"})
        return res

    MT.fit_pca_whiten, MT.fit_lda_svd, MT.fit_standard_scaler_t, MT.fit_logistic_gpu = pca, lda, ss, lg
    for n in list(MT.FITTERS):
        MT.FITTERS[n] = (lambda nm: (lambda Ft, F32, sd: wrap(nm)(Ft, F32, sd)))(n)
    MT.evaluate_key = evaluate_key


def _install_spins(root: Path) -> None:
    from mass_probe.experiments import abo_spins_readout as AS
    from mass_probe.v2_fair.spins import readout as SR

    orig_fit, orig_key, orig_run_key = AS._fit, SR.run_spins_key, SR.run_key

    def run_key(store, frame, layer, pooling, out_dir, *a, **k):
        _TLS.spins_rep = Path(store.path).parent.name
        try:
            return orig_run_key(store, frame, layer, pooling, out_dir, *a, **k)
        finally:
            _TLS.spins_rep = None

    def fit(X, train, val, cfg):
        f = orig_fit(X, train, val, cfg)
        rec = getattr(_TLS, "spins", None)
        if rec is not None:
            rec.append(f)
        return f

    def run_spins_key(X, frame, model, layer, representation, data_root, cfg=None, log=print):
        _TLS.spins = []
        try:
            res = orig_key(X, frame, model, layer, representation, data_root, cfg, log=log)
            fits = _TLS.spins
        finally:
            _TLS.spins = None
        names = list(res["fold_alphas"])
        arr = _ridge_arrays(fits, names)
        rep = getattr(_TLS, "spins_rep", None) or "rep"
        _write(root / model / rep / layer, arr, {
            "experiment": os.environ.get("V2F_SAVE_HEADS_TAG", "spins"), "model": model, "key": layer,
            "spins_rep": rep, "pooling": representation, "rule": RIDGE_RULE, "n_features": int(X.shape[1]), "folds": names,
            "skipped_folds": res.get("skipped"), "readout_code": "mass_probe.experiments.abo_spins_readout.run_spins_key"})
        return res

    AS._fit = fit
    SR.run_spins_key = run_spins_key
    SR.run_key = run_key


def install(root, which=("mass", "material", "spins")) -> Path:
    root = Path(root)
    for w in which:
        if w in _INSTALLED:
            continue
        {"mass": _install_mass, "material": _install_material, "spins": _install_spins}[w](root)
        _INSTALLED[w] = root
    print(f"[save_heads] installed {list(_INSTALLED)} -> {root}", flush=True)
    return root


def install_from_env() -> Optional[Path]:
    r = os.environ.get("V2F_SAVE_HEADS", "")
    if not r:
        return None
    which = tuple(x for x in os.environ.get("V2F_SAVE_HEADS_WHICH", "mass,material,spins").split(",") if x)
    return install(r, which)


def replay_ridge(head_dir, X: np.ndarray, fold: str) -> np.ndarray:
    z = np.load(Path(head_dir) / "head.npz")
    i = list(z["fold_names"]).index(fold)
    Xf = np.asarray(X, np.float32).astype(np.float64)
    return ((Xf - z["mean"][i]) / z["scale"][i]) @ z["coef"][i] + z["intercept"][i]


def replay_material(head_dir, F: np.ndarray, split: str, readout: str, ia, ib, device: str = "cpu") -> np.ndarray:
    """Returns scores (R3/R0 cosine; R1 probability), corresponding to the score column of predictions.parquet."""
    import torch
    from scipy.special import expit

    from mass_probe.material_pair.readout_gpu import l2_normalize_t, pca_transform, standard_scale_t

    z = np.load(Path(head_dir) / "head.npz")
    g = lambda k: torch.as_tensor(z[f"{split}__{readout}__{k}"], device=device)
    F32 = torch.as_tensor(np.ascontiguousarray(F, dtype=np.float32), device=device)
    Ft = F32.to(torch.float64)
    ia_t = torch.as_tensor(np.asarray(ia, np.int64), device=device)
    ib_t = torch.as_tensor(np.asarray(ib, np.int64), device=device)
    if readout == "R0":
        P = l2_normalize_t(Ft)
        return torch.sum(P[ia_t] * P[ib_t], 1).cpu().numpy()
    if readout == "R3":
        P = l2_normalize_t((pca_transform(l2_normalize_t(Ft), g("pca_mean"), g("pca_comps"), g("pca_scale")) - g("lda_xbar"))
                           @ g("lda_scalings"))
        return torch.sum(P[ia_t] * P[ib_t], 1).cpu().numpy()
    a, b = F32[ia_t], F32[ib_t]
    X = standard_scale_t(torch.cat([torch.abs(a - b), a * b], 1), g("scaler_mean"), g("scaler_scale"))
    return expit((X @ g("w") + float(z[f"{split}__R1__b"])).cpu().numpy())
