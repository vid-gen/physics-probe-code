"""Pair-verification metrics + material-cluster bootstrap.

All metrics accept optional non-negative pair weights so that the same code path serves the
point estimate (weights = 1) and every bootstrap replicate.

Metric definitions (label 1 = same material, score = cosine similarity, higher = more similar):
  auroc      Mann-Whitney AUROC, ties count 1/2 (= trapezoidal ROC area = sklearn roc_auc_score).
  ap         average precision, sklearn step definition sum_k (R_k - R_{k-1}) P_k.
  eer        equal error rate; linear interpolation of FPR/FNR between the two operating
             points where FNR - FPR changes sign.
  fpr_at_tpr90  FPR of the first (highest) threshold whose TPR >= 0.9 (no interpolation).
  cohen_d    (mean_pos - mean_neg) / pooled sd, pooled var = (SS_pos + SS_neg) / (W_pos + W_neg - 2)
             (classical formula when all weights are 1).
  acc_best   max over thresholds of accuracy on the given pair set (incl. "all negative");
             note the pair set is 1:5 pos:neg, so the majority baseline is 5/6 = 0.8333.
  bal_acc_best  max over thresholds of (TPR + TNR) / 2 (extra, class-balance free).
  mean_pos, mean_neg  class means of the score.

Cluster bootstrap (fixed for the whole R2):
  materials = sorted unique materials appearing in the pair set (both ends of every pair);
  replicate b draws len(materials) materials with replacement (rng = default_rng(seed));
  c_m = multiplicity of material m in the draw. The induced pair set weights every pair
  (a, b) by w = c_{mat(a)} * c_{mat(b)} (positive pairs: c_m^2; negatives: c_ma * c_mb).
  Pairs whose material is not drawn get weight 0.
  Prevalence normalisation: because E[c_m^2] ~ 2 while E[c_a c_b] ~ 1, raw induced weights
  roughly double the positive share, which biases prevalence-dependent metrics (AP, acc_best,
  and the class weighting inside Cohen's d). In every replicate the positive weights are
  therefore rescaled so that sum(w_pos) / sum(w_neg) equals the observed n_pos / n_neg of the
  evaluated pair set. Ranking metrics that are invariant to per-class scaling (AUROC, EER,
  FPR@TPR90, bal_acc_best) are unaffected by this rescaling.
  Two methods (or two subsets) evaluated on
  the same pair universe use the SAME count matrix, so paired differences are computed
  replicate-by-replicate. CI = percentile [2.5, 97.5].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METRIC_NAMES = ["auroc", "ap", "eer", "fpr_at_tpr90", "cohen_d", "acc_best", "bal_acc_best",
                "mean_pos", "mean_neg"]
N_BOOT = 1000
BOOT_SEED = 0


def material_of(ids: np.ndarray) -> np.ndarray:
    """'<material>/p<pos>/s<sen>[/<frame file>]' -> '<material>'."""
    return np.array([s.split("/", 1)[0] for s in ids], dtype=object)


@dataclass
class SortedScores:
    """Scores sorted once (descending) with tie groups; reused for many weight vectors."""
    order: np.ndarray
    s: np.ndarray
    y: np.ndarray
    gid: np.ndarray
    n_groups: int
    group_score: np.ndarray
    group_starts: np.ndarray

    @classmethod
    def build(cls, scores: np.ndarray, labels: np.ndarray) -> SortedScores:
        scores = np.asarray(scores, dtype=np.float64)
        labels = np.asarray(labels).astype(bool)
        if scores.shape != labels.shape or scores.ndim != 1:
            raise ValueError("scores and labels must be 1-d and of equal length")
        if not np.all(np.isfinite(scores)):
            raise ValueError("non-finite scores")
        order = np.argsort(-scores, kind="stable")
        s = scores[order]
        y = labels[order]
        new = np.empty(len(s), dtype=bool)
        if len(s):
            new[0] = True
            new[1:] = s[1:] != s[:-1]
        gid = np.cumsum(new) - 1
        return cls(order=order, s=s, y=y, gid=gid, n_groups=int(new.sum()),
                   group_score=s[new], group_starts=np.flatnonzero(new))


def _moments(wp_sum: float, wn_sum: float, s1p: float, s1n: float, s2p: float,
             s2n: float) -> tuple[float, float, float]:
    """(cohen_d, mean_pos, mean_neg) from weighted sums (W, sum w s, sum w s^2) per class."""
    mp = s1p / wp_sum
    mn = s1n / wn_sum
    ss_p = max(s2p - wp_sum * mp * mp, 0.0)
    ss_n = max(s2n - wn_sum * mn * mn, 0.0)
    dof = wp_sum + wn_sum - 2.0
    sd = np.sqrt((ss_p + ss_n) / dof) if dof > 0 else np.nan
    d = float((mp - mn) / sd) if (np.isfinite(sd) and sd > 0) else np.nan
    return d, float(mp), float(mn)


def metrics_sorted(ss: SortedScores, w_sorted: np.ndarray | None = None,
                   moments: bool = True) -> dict[str, float]:
    """All metrics for weights given in SORTED order (None = unit weights).
    moments=False skips cohen_d / mean_pos / mean_neg (left NaN)."""
    y = ss.y
    if w_sorted is None:
        w_sorted = np.ones(len(ss.s), dtype=np.float64)
    w_sorted = np.asarray(w_sorted, dtype=np.float64)
    wp = np.where(y, w_sorted, 0.0)
    wn = w_sorted - wp
    if ss.n_groups == len(ss.s):
        tp = np.cumsum(wp)
        fp = np.cumsum(wn)
    else:
        starts = ss.group_starts
        tp = np.cumsum(np.add.reduceat(wp, starts))
        fp = np.cumsum(np.add.reduceat(wn, starts))
    p_tot = tp[-1]
    n_tot = fp[-1]
    out = dict.fromkeys(METRIC_NAMES, np.nan)
    if p_tot <= 0 or n_tot <= 0:
        return out
    tpr = tp / p_tot
    fpr = fp / n_tot
    dfpr = np.diff(fpr, prepend=0.0)
    tpr_prev = np.concatenate([[0.0], tpr[:-1]])
    out["auroc"] = float(np.dot(dfpr, tpr + tpr_prev) * 0.5)
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.ones_like(tp), where=denom > 0)
    out["ap"] = float(np.dot(np.diff(tpr, prepend=0.0), prec))
    d = (1.0 - tpr) - fpr
    i = int(np.argmax(d <= 0))
    if i == 0:
        d0, f0 = 1.0, 0.0
    else:
        d0, f0 = d[i - 1], fpr[i - 1]
    d1, f1 = d[i], fpr[i]
    t = d0 / (d0 - d1) if d0 != d1 else 0.0
    out["eer"] = float(f0 + t * (f1 - f0))
    j = int(np.argmax(tpr >= 0.9 - 1e-12))
    out["fpr_at_tpr90"] = float(fpr[j])
    acc = (tp - fp + n_tot) / (p_tot + n_tot)
    out["acc_best"] = float(max(acc.max(), n_tot / (p_tot + n_tot)))
    out["bal_acc_best"] = float(max(np.max(tpr - fpr), 0.0) * 0.5 + 0.5)
    if moments:
        s = ss.s
        out["cohen_d"], out["mean_pos"], out["mean_neg"] = _moments(
            p_tot, n_tot, float(np.dot(wp, s)), float(np.dot(wn, s)),
            float(np.dot(wp, s * s)), float(np.dot(wn, s * s)))
    return out


def pair_metrics(scores: np.ndarray, labels: np.ndarray,
                 weights: np.ndarray | None = None) -> dict[str, float]:
    """Metrics for one (optionally weighted) pair set; weights in original order."""
    ss = SortedScores.build(scores, labels)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)[ss.order]
    return metrics_sorted(ss, w)


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold (predict same material iff score >= thr) maximising plain accuracy."""
    ss = SortedScores.build(scores, labels)
    tp = np.cumsum(np.bincount(ss.gid, weights=ss.y.astype(float), minlength=ss.n_groups))
    fp = np.cumsum(np.bincount(ss.gid, weights=(~ss.y).astype(float), minlength=ss.n_groups))
    acc = tp + (fp[-1] - fp)
    k = int(np.argmax(acc))
    if acc[k] <= fp[-1]:
        return float(np.inf)
    return float(ss.group_score[k])


def boot_counts(n_materials: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """(n_boot, n_materials) multiplicity matrix of the material resamples."""
    rng = np.random.default_rng(seed)
    counts = np.empty((n_boot, n_materials), dtype=np.int32)
    for b in range(n_boot):
        idx = rng.integers(0, n_materials, size=n_materials)
        counts[b] = np.bincount(idx, minlength=n_materials)
    return counts


class PairUniverse:
    """A fixed pair set (ids + labels) with its material index and bootstrap counts."""

    def __init__(self, a_id: np.ndarray, b_id: np.ndarray, labels: np.ndarray,
                 n_boot: int = N_BOOT, seed: int = BOOT_SEED):
        ma = material_of(np.asarray(a_id))
        mb = material_of(np.asarray(b_id))
        self.materials = np.array(sorted(set(ma) | set(mb)), dtype=object)
        lut = {m: i for i, m in enumerate(self.materials)}
        self.ia = np.array([lut[m] for m in ma], dtype=np.int64)
        self.ib = np.array([lut[m] for m in mb], dtype=np.int64)
        self.labels = np.asarray(labels).astype(bool)
        if np.any(self.labels != (self.ia == self.ib)):
            raise ValueError("label must equal same-material")
        m = len(self.materials)
        key = np.minimum(self.ia, self.ib) * m + np.maximum(self.ia, self.ib)
        self.ckeys, self.cluster = np.unique(key, return_inverse=True)
        self.c_a = self.ckeys // m
        self.c_b = self.ckeys % m
        self.n_boot = n_boot
        self.seed = seed
        self.counts = boot_counts(m, n_boot, seed)

    def __len__(self) -> int:
        return len(self.labels)

    def replicate_weights(self, b: int, mask: np.ndarray | None = None,
                          normalise: bool = True) -> np.ndarray:
        """Pair weights (original order, restricted to mask) of replicate b; c_a * c_b, with
        positives rescaled to the observed pos/neg ratio of the masked set if normalise."""
        c = self.counts[b].astype(np.float64)
        w = (c[self.c_a] * c[self.c_b])[self.cluster]
        lab = self.labels
        if mask is not None:
            w, lab = w[mask], lab[mask]
        if normalise:
            wp, wn = w[lab].sum(), w[~lab].sum()
            if wp > 0 and wn > 0:
                w = np.where(lab, w * (lab.sum() / (~lab).sum()) / (wp / wn), w)
        return w


def bootstrap_metrics(universe: PairUniverse, scores: np.ndarray,
                      mask: np.ndarray | None = None) -> tuple[dict[str, float], np.ndarray]:
    """Point estimate + (n_boot, n_metrics) replicate matrix on universe[mask]."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(universe):
        raise ValueError("scores length != universe length")
    sel = np.arange(len(universe)) if mask is None else np.flatnonzero(mask)
    ss = SortedScores.build(scores[sel], universe.labels[sel])
    point = metrics_sorted(ss)
    cl = universe.cluster[sel]
    cl_sorted = cl[ss.order]
    k = len(universe.ckeys)
    sc = scores[sel]
    n_k = np.bincount(cl, minlength=k).astype(np.float64)
    s1_k = np.bincount(cl, weights=sc, minlength=k)
    s2_k = np.bincount(cl, weights=sc * sc, minlength=k)
    pos_k = universe.c_a == universe.c_b
    ratio_obs = float(universe.labels[sel].sum()) / float((~universe.labels[sel]).sum())
    reps = np.empty((universe.n_boot, len(METRIC_NAMES)), dtype=np.float64)
    i_d, i_mp, i_mn = (METRIC_NAMES.index(x) for x in ("cohen_d", "mean_pos", "mean_neg"))
    for b in range(universe.n_boot):
        c = universe.counts[b].astype(np.float64)
        wc = c[universe.c_a] * c[universe.c_b]
        wn_ = wc * n_k
        wp_sum, wn_sum = wn_[pos_k].sum(), wn_[~pos_k].sum()
        if wp_sum > 0 and wn_sum > 0:
            wc = np.where(pos_k, wc * ratio_obs / (wp_sum / wn_sum), wc)
            wn_ = wc * n_k
            wp_sum = wn_[pos_k].sum()
        r = metrics_sorted(ss, wc[cl_sorted], moments=False)
        reps[b] = [r[m] for m in METRIC_NAMES]
        if wp_sum > 0 and wn_sum > 0:
            ws1, ws2 = wc * s1_k, wc * s2_k
            reps[b, i_d], reps[b, i_mp], reps[b, i_mn] = _moments(
                wp_sum, wn_sum, ws1[pos_k].sum(), ws1[~pos_k].sum(), ws2[pos_k].sum(),
                ws2[~pos_k].sum())
    return point, reps


def percentile_ci(reps: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    lo = np.nanpercentile(reps, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(reps, 100 * (1 - alpha / 2), axis=0)
    return lo, hi


def retrieval_top1(emb: np.ndarray, materials: np.ndarray, groups: np.ndarray,
                   sensors: np.ndarray | None = None, cross_sensor: bool = False,
                   return_nn: bool = False):
    """Per-query top-1 hit (bool): nearest neighbour by cosine among the OTHER items of the
    same group (fold test set). emb need not be normalised.
    cross_sensor=True restricts the gallery of each query to items of a different sensor.
    return_nn=True also returns the global index of each query's neighbour."""
    emb = np.asarray(emb, dtype=np.float64)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    materials = np.asarray(materials)
    groups = np.asarray(groups)
    hit = np.zeros(len(emb), dtype=bool)
    nn_all = np.full(len(emb), -1, dtype=np.int64)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        sim = emb[idx] @ emb[idx].T
        np.fill_diagonal(sim, -np.inf)
        if cross_sensor:
            sen = np.asarray(sensors)[idx]
            sim[sen[:, None] == sen[None, :]] = -np.inf
        nn = np.argmax(sim, axis=1)
        hit[idx] = materials[idx][nn] == materials[idx]
        nn_all[idx] = idx[nn]
    return (hit, nn_all) if return_nn else hit


def retrieval_chance(materials: np.ndarray, groups: np.ndarray) -> float:
    """Expected top-1 hit rate of a random neighbour: mean over queries of (n_m - 1)/(n_g - 1)."""
    materials = np.asarray(materials)
    groups = np.asarray(groups)
    p = np.zeros(len(materials))
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        _, inv, cnt = np.unique(materials[idx], return_inverse=True, return_counts=True)
        p[idx] = (cnt[inv] - 1) / (len(idx) - 1)
    return float(p.mean())


def bootstrap_rate(hits: np.ndarray, materials: np.ndarray, material_list: np.ndarray,
                   counts: np.ndarray) -> np.ndarray:
    """Cluster-bootstrap replicates of a per-query rate: query weight = c_{material(query)}
    (the gallery stays fixed)."""
    lut = {m: i for i, m in enumerate(material_list)}
    mi = np.array([lut[m] for m in materials], dtype=np.int64)
    h = np.asarray(hits, dtype=np.float64)
    num = np.stack([np.bincount(mi, weights=h, minlength=len(material_list))])[0]
    den = np.bincount(mi, minlength=len(material_list)).astype(np.float64)
    c = counts.astype(np.float64)
    return (c @ num) / (c @ den)
