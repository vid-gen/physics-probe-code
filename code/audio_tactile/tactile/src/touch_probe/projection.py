"""P1 linear projection probe.

z = W f with W in R^{128 x d}, no bias, no non-linearity; similarity = cos(W f_a, W f_b).
Two training losses (same batch sampler, same init, same optimiser):
  P1supcon : SupCon (Khosla et al. 2020, L_out), tau = 0.1, labels = material_id.
  P1pair   : naive pairwise loss over all i<j pairs of the batch,
             positive (same material): (1 - cos)^2 ; negative: max(0, cos - 0.3)^2 ;
             loss = mean over all i<j pairs of the batch.
Batch: 32 training materials (without replacement) x 4 sequences of each (without replacement)
       x 1 random usable_pair frame of each sequence (any of its 16 frames, not only uniform5).
Epoch: ceil(n_train_sequences / 128) batches. Up to 50 epochs; AdamW lr 1e-3, wd 1e-4.
Input: every frame feature is L2-normalised before W.
Model selection: after every epoch, sequence-level pair AUROC on the fold's *val* materials
       (positives fully enumerated, negatives 5x, built with touch_probe.pairs.build_pairs);
       the earliest epoch with the maximal val AUROC (epochs 1..50) is kept. Test materials
       are never loaded by the training code (asserted).
Inference: frame level  -> cos(W f_a, W f_b) on the frame pairs;
           sequence level -> f_seq = L2norm(mean of the raw features of the 5 uniform5 frames),
           then cos(W f_seq_a, W f_seq_b)  (mean first, then normalise; same as P0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from touch_probe.pairs import build_pairs, frame_items, seq_items

PROJ_DIM = 128
TAU = 0.1
MARGIN = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 50
N_MAT_PER_BATCH = 32
N_SEQ_PER_MAT = 4
VAL_PAIR_RNG_CODE = 2
METHODS = ("P1supcon", "P1pair")
LEVEL_CODES = {"frame": 0, "seq": 1}


class LinearProjection(nn.Module):
    """z = W f, W in R^{out_dim x in_dim}, no bias."""

    def __init__(self, in_dim: int, out_dim: int = PROJ_DIM) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)

    @property
    def weight(self) -> torch.Tensor:
        return self.proj.weight

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.proj(f)


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    """SupCon L_out: mean over anchors of -mean_{p in P(i)} log softmax_{a != i}(z_i.z_a / tau)[p]."""
    z = nn.functional.normalize(z, dim=1)
    n = z.shape[0]
    logits = z @ z.T / tau
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    n_pos = pos.sum(1)
    if (n_pos == 0).any():
        raise ValueError("every anchor needs at least one positive")
    per_anchor = -(log_prob.masked_fill(~pos, 0.0).sum(1)) / n_pos
    return per_anchor.mean()


def pair_loss(z: torch.Tensor, labels: torch.Tensor, margin: float = MARGIN) -> torch.Tensor:
    """Mean over all i<j pairs: (1-cos)^2 for same label, max(0, cos-margin)^2 otherwise."""
    z = nn.functional.normalize(z, dim=1)
    cos = z @ z.T
    iu, ju = torch.triu_indices(z.shape[0], z.shape[0], offset=1, device=z.device)
    c = cos[iu, ju]
    same = labels[iu] == labels[ju]
    loss = torch.where(same, (1.0 - c) ** 2, torch.clamp(c - margin, min=0.0) ** 2)
    return loss.mean()


LOSSES = {"P1supcon": supcon_loss, "P1pair": pair_loss}


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def split_roles(split: pd.DataFrame, fold: int) -> dict[str, list[str]]:
    s = split[split.fold == fold]
    roles = {r: sorted(s.loc[s.role == r, "material_id"]) for r in ("train", "val", "test")}
    tr, va, te = (set(roles[r]) for r in ("train", "val", "test"))
    if tr & va or tr & te or va & te:
        raise AssertionError(f"fold {fold}: train/val/test materials overlap")
    return roles


def seq_feature_matrix(feats: np.ndarray, index: pd.DataFrame,
                       seq_ids: list[str] | np.ndarray) -> np.ndarray:
    """Sequence feature = L2norm(mean of the raw features of the sequence's uniform5 frames)."""
    u = index[index.uniform5 & index.usable_pair & index.sequence_id.isin(set(seq_ids))]
    rows = u.groupby("sequence_id").feat_row.apply(np.asarray)
    missing = set(seq_ids) - set(rows.index)
    if missing:
        raise KeyError(f"{len(missing)} sequences without uniform5 frames")
    out = np.stack([feats[rows[s]].astype(np.float64).mean(0) for s in seq_ids])
    return l2n(out)


@dataclass
class TrainData:
    """Only training-material frames (for batches) and val-material sequences (for selection)."""

    feats_train: np.ndarray
    seq_rows: dict[str, np.ndarray]
    mat_seqs: dict[str, list[str]]
    val_seq_feats: np.ndarray
    val_pair_a: np.ndarray
    val_pair_b: np.ndarray
    val_labels: np.ndarray
    used_materials: set[str] = field(default_factory=set)
    n_train_seqs: int = 0


def build_train_data(feats: np.ndarray, index: pd.DataFrame, manifest: pd.DataFrame,
                     roles: dict[str, list[str]], split_seed: int, fold: int) -> TrainData:
    test = set(roles["test"])
    train_m, val_m = set(roles["train"]), set(roles["val"])
    assert not (train_m | val_m) & test, "train/val materials overlap test"
    tr_idx = index[index.usable_pair & index.material_id.isin(train_m)].reset_index(drop=True)
    assert not set(tr_idx.material_id) & test
    feats_train = l2n(feats[tr_idx.feat_row.to_numpy()])
    seq_rows = {s: g.index.to_numpy() for s, g in tr_idx.groupby("sequence_id")}
    mat_seqs = {m: sorted(g.sequence_id.unique()) for m, g in tr_idx.groupby("material_id")}
    val_items = seq_items(manifest, sorted(val_m))
    assert not set(val_items.material_id) & test
    vp = build_pairs(val_items, fold, np.random.default_rng([split_seed, fold, VAL_PAIR_RNG_CODE]))
    val_ids = sorted(val_items.id)
    pos = {s: i for i, s in enumerate(val_ids)}
    val_idx = index[index.material_id.isin(val_m)]
    assert not set(val_idx.material_id) & test
    return TrainData(
        feats_train=feats_train, seq_rows=seq_rows, mat_seqs=mat_seqs,
        val_seq_feats=seq_feature_matrix(feats, val_idx, val_ids),
        val_pair_a=vp.a_id.map(pos).to_numpy(), val_pair_b=vp.b_id.map(pos).to_numpy(),
        val_labels=vp.label.to_numpy(),
        used_materials=set(tr_idx.material_id) | set(val_items.material_id),
        n_train_seqs=len(seq_rows),
    )


def sample_batch(rng: np.random.Generator, data: TrainData,
                 n_mat: int = N_MAT_PER_BATCH, n_seq: int = N_SEQ_PER_MAT
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Return (row indices into feats_train, integer material labels)."""
    mats = sorted(data.mat_seqs)
    chosen = rng.choice(len(mats), size=n_mat, replace=False)
    rows, labels = [], []
    for lab, mi in enumerate(chosen):
        seqs = data.mat_seqs[mats[mi]]
        for si in rng.choice(len(seqs), size=n_seq, replace=False):
            r = data.seq_rows[seqs[si]]
            rows.append(r[rng.integers(len(r))])
            labels.append(lab)
    return np.asarray(rows), np.asarray(labels)


def pair_cos(z: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    zn = l2n(z)
    return np.einsum("ij,ij->i", zn[a], zn[b]).astype(np.float32)


@torch.no_grad()
def project(model: LinearProjection, x: np.ndarray, device: str) -> np.ndarray:
    return model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
                 ).cpu().numpy()


def val_auroc(model: LinearProjection, data: TrainData, device: str) -> float:
    z = project(model, data.val_seq_feats, device)
    return float(roc_auc_score(data.val_labels, pair_cos(z, data.val_pair_a, data.val_pair_b)))


@dataclass
class TrainResult:
    weight: torch.Tensor
    curve: pd.DataFrame
    best_epoch: int
    best_val_auroc: float
    used_materials: set[str]
    n_batches_per_epoch: int


def set_fp32_exact() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def train_projection(data: TrainData, method: str, train_seed: int, split_seed: int, fold: int,
                     device: str = "cpu", max_epochs: int = MAX_EPOCHS) -> TrainResult:
    if method not in LOSSES:
        raise ValueError(method)
    set_fp32_exact()
    loss_fn = LOSSES[method]
    torch.manual_seed(train_seed)
    model = LinearProjection(data.feats_train.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng([train_seed, split_seed, fold])
    n_batches = math.ceil(data.n_train_seqs / (N_MAT_PER_BATCH * N_SEQ_PER_MAT))
    x_all = torch.from_numpy(data.feats_train).to(device)
    rec = [{"epoch": 0, "train_loss": float("nan"), "val_auroc": val_auroc(model, data, device)}]
    best_epoch, best_auc, best_w = -1, -np.inf, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for _ in range(n_batches):
            rows, labels = sample_batch(rng, data)
            z = model(x_all[torch.from_numpy(rows).to(device)])
            loss = loss_fn(z, torch.from_numpy(labels).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        auc = val_auroc(model, data, device)
        rec.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auroc": auc})
        if auc > best_auc:
            best_epoch, best_auc = epoch, auc
            best_w = model.weight.detach().cpu().clone()
    curve = pd.DataFrame(rec)
    curve["is_best"] = curve.epoch == best_epoch
    return TrainResult(weight=best_w, curve=curve, best_epoch=best_epoch, best_val_auroc=best_auc,
                       used_materials=data.used_materials, n_batches_per_epoch=n_batches)


def make_test_pairs(manifest: pd.DataFrame, test_materials: list[str], split_seed: int, fold: int,
                    level: str) -> pd.DataFrame:
    """Same rule and RNG as scripts/04_make_pairs.py (used for split seeds without pair files)."""
    item_fn = frame_items if level == "frame" else seq_items
    items = item_fn(manifest, sorted(test_materials))
    rng = np.random.default_rng([split_seed, fold, LEVEL_CODES[level]])
    return build_pairs(items, fold, rng)


def pair_sims(weight: torch.Tensor, feats: np.ndarray, index: pd.DataFrame, pairs: pd.DataFrame,
              level: str) -> pd.DataFrame:
    """Return pairs (all columns, same row order) + sim (float32) = cos(W x_a, W x_b)."""
    ids = np.union1d(pairs.a_id.to_numpy(dtype=object), pairs.b_id.to_numpy(dtype=object))
    if level == "frame":
        fr = index.set_index("frame_id").feat_row
        x = l2n(feats[fr.loc[ids].to_numpy()])
    elif level == "seq":
        x = seq_feature_matrix(feats, index, list(ids))
    else:
        raise ValueError(level)
    w = weight.detach().cpu().double().numpy()
    z = x.astype(np.float64) @ w.T
    pos = pd.Series(np.arange(len(ids)), index=ids)
    a = pos.loc[pairs.a_id.to_numpy(dtype=object)].to_numpy()
    b = pos.loc[pairs.b_id.to_numpy(dtype=object)].to_numpy()
    zn = z / np.linalg.norm(z, axis=1, keepdims=True)
    out = pairs.copy()
    out["sim"] = np.einsum("ij,ij->i", zn[a], zn[b]).astype(np.float32)
    return out
