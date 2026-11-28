"""Learned projection heads for the material-pair probe (plan material_pair_mlp_head, section 1).

Readout **R4** replaces R3's linear ``PCA-whiten -> LDA`` metric by a small
learned projection ``g``; a pair is scored ``cos(g(a), g(b))`` (symmetric by
construction) and thresholded on validation exactly like R0 / R3.

Three heads (``cfg["head"]``), all ending in a 64-d L2-normalised embedding:

* ``"R4"``     -- ``Linear(D,h) -> GELU -> Dropout(p) -> Linear(h,h) -> GELU ->
  Dropout(p) -> Linear(h,64) -> L2``, trained with **SupCon** (Khosla et al. 2020,
  the ``L_out`` form, temperature 0.1) on the training *instances* labelled by
  material: in a batch, every other same-material instance is a positive, all the
  rest are negatives; anchors with no positive in the batch are skipped.
* ``"R4lin"``  -- ``Linear(D,64) -> L2`` with the same SupCon loss / optimiser /
  early stopping (separates "non-linearity" from "loss + optimiser").
* ``"R4pair"`` -- the R4 network trained on the split's labelled *training pairs*
  with BCE on ``logit = s * cos(g(a), g(b)) + b`` (``s``, ``b`` learnable scalars,
  initialised ``s = 1 / 0.1 = 10`` and ``b = 0``, excluded from weight decay).

Fixed protocol (plan 1.1; ``cfg`` may only override ``head`` / ``h`` / ``p`` / ``wd``):
AdamW lr 1e-3 with cosine decay to 1e-5 over :data:`MAX_STEPS` = 3000 steps;
batch 256 drawn by a per-epoch reshuffle of the training items (drop-last when
there are at least 256 items, else the whole set is one batch); gradient-norm
clipping 1.0; the untrained network's validation AUROC is recorded as a diagnostic
(``val_auroc_init``, never a rollback candidate); every 50 steps the validation AUROC of ``cos(g(a), g(b))`` on the
validation pairs is computed (eval mode, no dropout); patience 10 evaluations
(500 steps) without a strict improvement stops training and the weights are
rolled back to the best validation evaluation.

The interface takes **no test data**: :func:`fit_proj_head` sees the training
instances (or training pairs for R4pair) and the validation pairs only, and returns
a fitted :class:`ProjHead` whose :meth:`ProjHead.embed` the caller applies to any
rows afterwards.  On CPU the same ``seed`` reproduces bit-identical embeddings
(``torch.manual_seed`` for init / dropout, ``numpy.random.default_rng`` for batch
order, deterministic algorithms on; the network is always initialised on CPU and
then moved, so the initial weights do not depend on the device).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "BATCH_SIZE",
    "EMBED_DIM",
    "EVAL_EVERY",
    "GRAD_CLIP",
    "HEADS",
    "LR_MAX",
    "LR_MIN",
    "MAX_STEPS",
    "PAIR_B_INIT",
    "PAIR_S_INIT",
    "PATIENCE",
    "TAU",
    "ProjHead",
    "fit_proj_head",
    "supcon_loss",
]

EMBED_DIM: int = 64
TAU: float = 0.1
LR_MAX: float = 1e-3
LR_MIN: float = 1e-5
BATCH_SIZE: int = 256
MAX_STEPS: int = 3000
GRAD_CLIP: float = 1.0
EVAL_EVERY: int = 50
PATIENCE: int = 10
PAIR_S_INIT: float = 1.0 / TAU
PAIR_B_INIT: float = 0.0
HEADS: Tuple[str, ...] = ("R4", "R4lin", "R4pair")
_CFG_KEYS = ("head", "h", "p", "wd")
_EMBED_CHUNK: int = 8192


def _torch():
    import torch

    return torch


def _build_network(D: int, head: str, h: Optional[int], p: Optional[float]):
    """The projection network (no final L2 -- applied in the forward helper)."""
    torch = _torch()
    nn = torch.nn
    if head == "R4lin":
        return nn.Sequential(nn.Linear(D, EMBED_DIM))
    if h is None or p is None:
        raise ValueError(f"head {head!r} needs cfg['h'] and cfg['p']")
    return nn.Sequential(
        nn.Linear(D, int(h)),
        nn.GELU(),
        nn.Dropout(float(p)),
        nn.Linear(int(h), int(h)),
        nn.GELU(),
        nn.Dropout(float(p)),
        nn.Linear(int(h), EMBED_DIM),
    )


def _embed_tensor(net, x):
    torch = _torch()
    return torch.nn.functional.normalize(net(x), p=2, dim=1, eps=1e-12)


def supcon_loss(z, labels, tau: float = TAU):
    """Supervised contrastive loss ``L_out`` (Khosla et al. 2020), single view.

    ``z`` -- (B, d) L2-normalised embeddings; ``labels`` -- (B,) int tensor.
    For anchor ``i`` with positive set ``P(i)`` (same label, ``j != i``):
    ``-1/|P(i)| * sum_{p in P(i)} log( exp(z_i.z_p/tau) / sum_{a != i} exp(z_i.z_a/tau) )``;
    averaged over anchors with ``|P(i)| > 0`` (0 if no anchor has a positive).
    """
    torch = _torch()
    B = z.shape[0]
    logits = (z @ z.T) / tau
    self_mask = torch.eye(B, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    n_pos = pos.sum(dim=1)
    has = n_pos > 0
    if not bool(has.any()):
        return z.sum() * 0.0
    log_prob = log_prob.masked_fill(~pos, 0.0)
    per_anchor = -log_prob.sum(dim=1)[has] / n_pos[has].to(z.dtype)
    return per_anchor.mean()


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    from mass_probe.material_pair.readout import safe_auroc

    return safe_auroc(y, s)


def _cos_lr(step: int) -> float:
    """Cosine learning rate at optimisation step ``step`` (0-based), LR_MAX -> LR_MIN over MAX_STEPS."""
    frac = min(max(step, 0), MAX_STEPS) / MAX_STEPS
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + np.cos(np.pi * frac))


@dataclass
class ProjHead:
    """A fitted projection head; :meth:`embed` maps (N, D) features to (N, 64) unit vectors."""

    head: str
    cfg: Dict[str, Any]
    seed: int
    net: Any
    device: str
    best_step: int
    stop_step: int
    early_stopped: bool
    best_val_auroc: float
    val_curve: List[Dict[str, float]] = field(default_factory=list)
    train_time_s: float = float("nan")
    n_train: int = 0
    n_train_classes: int = 0
    pair_scale: Optional[float] = None
    pair_bias: Optional[float] = None
    val_auroc_init: float = float("nan")

    def embed(self, X: np.ndarray) -> np.ndarray:
        """Embed rows of ``X`` (already preprocessed like the training features); float64 output."""
        torch = _torch()
        X = np.asarray(X, dtype=np.float32)
        out = np.empty((X.shape[0], EMBED_DIM), dtype=np.float64)
        self.net.eval()
        with torch.no_grad():
            for i in range(0, X.shape[0], _EMBED_CHUNK):
                xb = torch.from_numpy(np.ascontiguousarray(X[i : i + _EMBED_CHUNK])).to(self.device)
                out[i : i + _EMBED_CHUNK] = _embed_tensor(self.net, xb).double().cpu().numpy()
        return out

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.embed(X)

    def score_pairs(self, X: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
        """``cos(g(X[ia]), g(X[ib]))`` -- embeds only the unique rows touched."""
        ia = np.asarray(ia, dtype=np.int64)
        ib = np.asarray(ib, dtype=np.int64)
        uniq, inv = np.unique(np.concatenate([ia, ib]), return_inverse=True)
        E = self.embed(np.asarray(X)[uniq])
        ea, eb = E[inv[: ia.size]], E[inv[ia.size :]]
        return np.sum(ea * eb, axis=1)

    def diagnostics(self) -> Dict[str, Any]:
        """JSON-serialisable summary (no weights)."""
        return {
            "head": self.head, "cfg": dict(self.cfg), "seed": int(self.seed), "device": self.device,
            "best_step": int(self.best_step), "stop_step": int(self.stop_step),
            "early_stopped": bool(self.early_stopped), "best_val_auroc": float(self.best_val_auroc),
            "train_time_s": float(self.train_time_s), "n_train": int(self.n_train),
            "n_train_classes": int(self.n_train_classes),
            "pair_scale": self.pair_scale, "pair_bias": self.pair_bias,
            "val_auroc_init": float(self.val_auroc_init),
            "val_curve": list(self.val_curve),
        }


def _normalise_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    extra = set(cfg) - set(_CFG_KEYS)
    if extra:
        raise ValueError(f"cfg may only set {_CFG_KEYS}; got extra keys {sorted(extra)} (protocol is fixed, plan 1.1)")
    head = cfg.get("head", "R4")
    if head not in HEADS:
        raise ValueError(f"unknown head {head!r}; expected one of {HEADS}")
    if "wd" not in cfg:
        raise ValueError("cfg['wd'] is required")
    out: Dict[str, Any] = {"head": head, "wd": float(cfg["wd"])}
    if head == "R4lin":
        out["h"], out["p"] = None, None
    else:
        if "h" not in cfg or "p" not in cfg:
            raise ValueError(f"head {head!r} needs cfg['h'] and cfg['p']")
        out["h"], out["p"] = int(cfg["h"]), float(cfg["p"])
    return out


def _val_arrays(X_val_pairs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accept ``(Xa, Xb)`` or ``(X, ia, ib)``; return ``(X_unique, ia, ib)``."""
    if len(X_val_pairs) == 2:
        Xa = np.asarray(X_val_pairs[0], dtype=np.float32)
        Xb = np.asarray(X_val_pairs[1], dtype=np.float32)
        if Xa.shape != Xb.shape:
            raise ValueError("validation Xa / Xb shapes differ")
        n = Xa.shape[0]
        return np.concatenate([Xa, Xb], axis=0), np.arange(n), np.arange(n, 2 * n)
    if len(X_val_pairs) == 3:
        X, ia, ib = X_val_pairs
        return np.asarray(X, dtype=np.float32), np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64)
    raise ValueError("X_val_pairs must be (Xa, Xb) or (X, ia, ib)")


def fit_proj_head(
    X_tr: np.ndarray,
    mat_tr: Optional[Sequence[Any]],
    X_val_pairs: Sequence[np.ndarray],
    y_val: np.ndarray,
    cfg: Mapping[str, Any],
    seed: int,
    *,
    train_pairs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    device: str = "cpu",
) -> ProjHead:
    """Fit one projection head (plan 1.1) and return it; **no test data enters here**.

    Args:
        X_tr: (N, D) preprocessed training-instance features (L2 + StandardScaler done by the caller).
        mat_tr: (N,) material labels of ``X_tr`` (SupCon heads R4 / R4lin); ignored for R4pair.
        X_val_pairs: validation pairs as ``(Xa, Xb)`` or ``(X_val, ia, ib)`` (row indices into ``X_val``).
        y_val: (M,) 0/1 same-material labels of the validation pairs (early stopping on AUROC).
        cfg: ``{"head": "R4"|"R4lin"|"R4pair", "h": int, "p": float, "wd": float}``
            (``h`` / ``p`` unused for R4lin); nothing else can be overridden.
        seed: controls initialisation, dropout and batch order.
        train_pairs: R4pair only -- ``(ia, ib, y)`` row indices into ``X_tr`` plus 0/1 labels.
        device: torch device string (``"cpu"`` is bit-reproducible).
    """
    torch = _torch()
    c = _normalise_cfg(cfg)
    head = c["head"]
    X_tr = np.ascontiguousarray(np.asarray(X_tr, dtype=np.float32))
    N, D = X_tr.shape
    Xv, via, vib = _val_arrays(X_val_pairs)
    y_val = np.asarray(y_val).astype(int)
    if via.size != y_val.size:
        raise ValueError("y_val length does not match the validation pairs")

    if head == "R4pair":
        if train_pairs is None:
            raise ValueError("R4pair needs train_pairs=(ia, ib, y)")
        p_ia = np.asarray(train_pairs[0], dtype=np.int64)
        p_ib = np.asarray(train_pairs[1], dtype=np.int64)
        p_y = np.asarray(train_pairs[2], dtype=np.float32)
        n_items = int(p_ia.size)
        n_classes = int(np.unique(p_y).size)
    else:
        if mat_tr is None:
            raise ValueError(f"{head} needs mat_tr (material labels)")
        mats = np.asarray(list(mat_tr))
        if mats.size != N:
            raise ValueError("mat_tr length does not match X_tr")
        classes, lab = np.unique(mats, return_inverse=True)
        n_items = N
        n_classes = int(classes.size)

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.time()
    try:
        torch.manual_seed(int(seed))
        net = _build_network(D, head, c["h"], c["p"])
        net = net.to(device)
        params: List[Dict[str, Any]] = [{"params": list(net.parameters()), "weight_decay": c["wd"]}]
        scale = bias = None
        if head == "R4pair":
            scale = torch.nn.Parameter(torch.tensor(PAIR_S_INIT, dtype=torch.float32, device=device))
            bias = torch.nn.Parameter(torch.tensor(PAIR_B_INIT, dtype=torch.float32, device=device))
            params.append({"params": [scale, bias], "weight_decay": 0.0})
        opt = torch.optim.AdamW(params, lr=LR_MAX)

        Xt = torch.from_numpy(X_tr).to(device)
        Xv_t = torch.from_numpy(np.ascontiguousarray(Xv)).to(device)
        via_t = torch.from_numpy(via).to(device)
        vib_t = torch.from_numpy(vib).to(device)
        if head == "R4pair":
            pia_t = torch.from_numpy(p_ia).to(device)
            pib_t = torch.from_numpy(p_ib).to(device)
            py_t = torch.from_numpy(p_y).to(device)
        else:
            lab_t = torch.from_numpy(lab.astype(np.int64)).to(device)

        rng = np.random.default_rng(int(seed))
        bs = min(BATCH_SIZE, n_items)
        drop_last = n_items >= BATCH_SIZE

        def batches():
            while True:
                perm = rng.permutation(n_items)
                stop = (n_items // bs) * bs if drop_last else n_items
                for i in range(0, stop, bs):
                    yield perm[i : i + bs]

        def val_auroc() -> float:
            net.eval()
            with torch.no_grad():
                E = torch.cat([_embed_tensor(net, Xv_t[i : i + _EMBED_CHUNK]) for i in range(0, Xv_t.shape[0], _EMBED_CHUNK)])
                s = (E[via_t] * E[vib_t]).sum(dim=1).double().cpu().numpy()
            net.train()
            return _auroc(y_val, s)

        best_auc, best_step, best_state, best_extra = -np.inf, 0, None, (None, None)
        since_best = 0
        curve: List[Dict[str, float]] = []
        loss_acc: List[float] = []
        stop_step = MAX_STEPS
        early = False
        gen = batches()
        init_auc = val_auroc()
        net.train()
        for step in range(MAX_STEPS):
            for g in opt.param_groups:
                g["lr"] = _cos_lr(step)
            idx = torch.from_numpy(next(gen)).to(device)
            if head == "R4pair":
                ea = _embed_tensor(net, Xt[pia_t[idx]])
                eb = _embed_tensor(net, Xt[pib_t[idx]])
                logit = scale * (ea * eb).sum(dim=1) + bias
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, py_t[idx])
            else:
                loss = supcon_loss(_embed_tensor(net, Xt[idx]), lab_t[idx], TAU)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_params = list(net.parameters()) + ([scale, bias] if head == "R4pair" else [])
            torch.nn.utils.clip_grad_norm_(clip_params, GRAD_CLIP)
            opt.step()
            loss_acc.append(float(loss.detach().cpu()))
            done = step + 1
            if done % EVAL_EVERY == 0:
                auc = val_auroc()
                auc_cmp = auc if np.isfinite(auc) else -np.inf
                curve.append({"step": done, "val_auroc": float(auc), "train_loss": float(np.mean(loss_acc)),
                              "lr": float(_cos_lr(step))})
                loss_acc = []
                if auc_cmp > best_auc:
                    best_auc, best_step, since_best = auc_cmp, done, 0
                    best_state = copy.deepcopy({k: v.detach().clone() for k, v in net.state_dict().items()})
                    if head == "R4pair":
                        best_extra = (float(scale.detach().cpu()), float(bias.detach().cpu()))
                else:
                    since_best += 1
                    if since_best >= PATIENCE:
                        stop_step, early = done, True
                        break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
    finally:
        torch.use_deterministic_algorithms(prev_det)
    dt = time.time() - t0

    return ProjHead(
        head=head, cfg=c, seed=int(seed), net=net, device=str(device),
        best_step=int(best_step), stop_step=int(stop_step), early_stopped=bool(early),
        best_val_auroc=float(best_auc) if np.isfinite(best_auc) else float("nan"),
        val_curve=curve, train_time_s=float(dt), n_train=int(n_items), n_train_classes=n_classes,
        pair_scale=best_extra[0], pair_bias=best_extra[1], val_auroc_init=float(init_auc),
    )
