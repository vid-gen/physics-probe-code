"""ABO spins per-frame threshold mask (fully on GPU, torch implementation).

Notation (ABO spins protocol v1.0, section 2):
  d = max(255 - RGB)
  T = threshold + border flood fill: pixels with d <= 6 that are 4-connected to the image border are background,
      everything else is foreground; followed by a 3x3 opening
      (exactly equivalent to the earlier OpenCV v2 version: cv2.connectedComponents(connectivity=4) + MORPH_OPEN 3x3)
  H = closed near-white regions inside T: the 4-connected components of T & (d <= 6) whose area is > 0.2% of the image
  C = T \\ H (certain foreground)
  F = C | (H & S) (S is the model-tracked mask; for frames that fail the checks F = C)

Implementation notes:
  * Connectivity / flood fill does not use per-pixel iterative dilation (steps ~ geodesic diameter) but "run
    propagation": consecutive mask pixels in one row (or column) form a run, and if any pixel of a run is reached
    the whole run is reached; rows and columns are propagated alternately (scatter_reduce) until nothing changes,
    so the number of iterations = number of turns in the path, usually < 20.
    8-connectivity additionally propagates along the 4 diagonal shifts.
  * All tensors stay on the GPU; only final statistics go through .item()/.cpu().
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

NEAR_WHITE = 6
HOLE_AREA_FRAC = 0.002
MAX_ITERS = 10000


def decode_jpegs(paths: list[str], device: str | torch.device = "cuda") -> list[torch.Tensor]:
    """Read files (the CPU only reads bytes) -> nvjpeg GPU decode -> list[(3,H,W) uint8 cuda]."""
    import torchvision
    from torchvision.io import ImageReadMode

    data = [torchvision.io.read_file(p) for p in paths]
    out = torchvision.io.decode_jpeg(data, mode=ImageReadMode.RGB, device=device)
    return list(out) if isinstance(out, (list, tuple)) else [out]


def stack_by_shape(imgs: list[torch.Tensor]) -> dict[tuple[int, int], list[int]]:
    groups: dict[tuple[int, int], list[int]] = {}
    for i, im in enumerate(imgs):
        groups.setdefault((int(im.shape[-2]), int(im.shape[-1])), []).append(i)
    return groups


class _Runs:
    """Run structure of a mask along rows (or columns); segmented reduction without atomics (cumsum / cummin + endpoint gather)."""

    OFF = 1 << 32

    def __init__(self, mask: torch.Tensor, along_rows: bool):
        self.tr = not along_rows
        m = (mask.transpose(1, 2) if self.tr else mask).contiguous()
        self.shape = m.shape
        prev = F.pad(m[..., :-1], (1, 0), value=False)
        nxt = F.pad(m[..., 1:], (0, 1), value=False)
        start = (m & ~prev).reshape(-1)
        end = (m & ~nxt).reshape(-1)
        self.m = m.reshape(-1)
        ids = torch.cumsum(start, 0, dtype=torch.int64)
        self.idx = (ids - 1).clamp_min(0)
        self.starts = torch.nonzero(start).squeeze(1)
        self.ends = torch.nonzero(end).squeeze(1)
        self.ids = torch.where(self.m, ids, torch.zeros_like(ids))

    def _o(self, x):
        return (x.transpose(1, 2) if self.tr else x).contiguous().reshape(-1)

    def _b(self, xf):
        x = xf.reshape(self.shape)
        return x.transpose(1, 2) if self.tr else x

    def any(self, r: torch.Tensor) -> torch.Tensor:
        if self.starts.numel() == 0:
            return r & False
        rf = self._o(r).to(torch.int32)
        cs = torch.cumsum(rf.reshape(-1, self.shape[-1]), 1, dtype=torch.int32).reshape(-1)
        tot = cs[self.ends] - cs[self.starts] + rf[self.starts]
        return self._b((tot > 0)[self.idx] & self.m)

    def min(self, lab: torch.Tensor) -> torch.Tensor:
        """lab int64 (B,H,W), values in [0, 2^32); entries outside the mask keep their value."""
        if self.starts.numel() == 0:
            return lab
        lf = self._o(lab)
        big = torch.iinfo(torch.int64).max
        v = torch.where(self.m, lf - self.ids * self.OFF, torch.full_like(lf, big))
        cm = torch.cummin(v.reshape(-1, self.shape[-1]), 1).values.reshape(-1)
        runmin = cm[self.ends] + torch.arange(1, self.ends.numel() + 1, device=lf.device) * self.OFF
        return self._b(torch.where(self.m, runmin[self.idx], lf))


def _shift(x: torch.Tensor, dy: int, dx: int, fill) -> torch.Tensor:
    """out[y,x] = x[y-dy, x-dx] (out-of-range filled with fill). x (B,H,W)."""
    _B, H, W = x.shape
    out = torch.full_like(x, fill)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[:, yd, xd] = x[:, ys, xs]
    return out


_DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def reach_from_seeds(mask: torch.Tensor, seeds: torch.Tensor, connectivity: int = 4) -> torch.Tensor:
    """Pixels inside mask that are connected to seeds (connectivity 4 or 8). mask/seeds (B,H,W) bool."""
    rows, cols = _Runs(mask, True), _Runs(mask, False)
    r = seeds & mask
    for _ in range(MAX_ITERS):
        r1 = cols.any(rows.any(r))
        if connectivity == 8:
            d = r1
            for dy, dx in _DIAG:
                d = d | _shift(r1, dy, dx, False)
            r1 = d & mask
        if torch.equal(r1, r):
            break
        r = r1
    return r


def label_components(mask: torch.Tensor, connectivity: int = 4) -> torch.Tensor:
    """Connected-component labels (int64; non-mask = 0; one label per component = smallest global linear index in the component + 1)."""
    B, H, W = mask.shape
    assert B * H * W < (1 << 32)
    big = torch.iinfo(torch.int64).max
    lin = torch.arange(1, B * H * W + 1, device=mask.device, dtype=torch.int64).reshape(B, H, W)
    lab = torch.where(mask, lin, torch.full_like(lin, big))
    rows, cols = _Runs(mask, True), _Runs(mask, False)
    for _ in range(MAX_ITERS):
        l1 = cols.min(rows.min(lab))
        if connectivity == 8:
            d = l1
            for dy, dx in _DIAG:
                d = torch.minimum(d, _shift(l1, dy, dx, big))
            l1 = torch.where(mask, d, l1)
        if torch.equal(l1, lab):
            break
        lab = l1
    return torch.where(mask, lab, torch.zeros_like(lab))


def binary_open3(m: torch.Tensor) -> torch.Tensor:
    """3x3 opening with the same border semantics as the cv2.morphologyEx default (outside treated as 1 when eroding, 0 when dilating)."""
    x = m[:, None].to(torch.float16)
    er = -F.max_pool2d(-x, 3, 1, 1)
    di = F.max_pool2d(er, 3, 1, 1)
    return di[:, 0] > 0.5


def binary_erode(m: torch.Tensor, r: int) -> torch.Tensor:
    x = m[:, None].to(torch.float16)
    k = 2 * r + 1
    return (-F.max_pool2d(-x, k, 1, r))[:, 0] > 0.5


@dataclass
class ThresholdOut:
    T: torch.Tensor
    H: torch.Tensor
    C: torch.Tensor
    d: torch.Tensor
    metrics: dict[str, torch.Tensor]


def near_white_distance(img: torch.Tensor) -> torch.Tensor:
    """img (B,3,H,W) uint8 -> d = max(255-RGB) = 255 - min(RGB), uint8."""
    return 255 - img.amin(dim=1)


def threshold_masks(img: torch.Tensor, t: int = NEAR_WHITE, hole_frac: float = HOLE_AREA_FRAC,
                    open3: bool = True, with_ncc: bool = True) -> ThresholdOut:
    """img (B,3,H,W) uint8 cuda (same size) -> T/H/C and per-frame metrics."""
    B, _, Hh, Ww = img.shape
    d = near_white_distance(img)
    white = d <= t
    border = torch.zeros_like(white)
    border[:, 0, :] = True
    border[:, -1, :] = True
    border[:, :, 0] = True
    border[:, :, -1] = True
    bg = reach_from_seeds(white, white & border, connectivity=4)
    T = ~bg
    if open3:
        T = binary_open3(T)
    hole = T & white
    lab = label_components(hole, connectivity=4)
    flat = lab.reshape(-1)
    nz = flat > 0
    uniq, inv = torch.unique(flat[nz], return_inverse=True)
    cnt = torch.bincount(inv, minlength=uniq.numel())
    keep = cnt > hole_frac * (Hh * Ww)
    Hm = torch.zeros_like(flat, dtype=torch.bool)
    Hm[nz] = keep[inv]
    Hm = Hm.reshape(B, Hh, Ww)
    C = T & ~Hm
    frame_of = (uniq - 1) // (Hh * Ww)
    n_big = torch.bincount(frame_of[keep], minlength=B)
    met = frame_metrics(T, Hm, C, d, t)
    met["n_bighole"] = n_big
    if with_ncc:
        labT = label_components(T, connectivity=8)
        uT = torch.unique(labT[labT > 0])
        met["ncc"] = torch.bincount((uT - 1) // (Hh * Ww), minlength=B)
    return ThresholdOut(T=T, H=Hm, C=C, d=d, metrics=met)


def frame_metrics(T, H, C, d, t=NEAR_WHITE) -> dict[str, torch.Tensor]:
    B = T.shape[0]
    tf = T.reshape(B, -1).float()
    fg = tf.sum(1)
    out = {
        "fg_frac": tf.mean(1),
        "c_frac": C.reshape(B, -1).float().mean(1),
        "bighole_frac": H.reshape(B, -1).float().sum(1) / fg.clamp_min(1),
        "border_touch": T[:, 0].float().mean(1) + T[:, -1].float().mean(1)
        + T[:, :, 0].float().mean(1) + T[:, :, -1].float().mean(1),
        "border_white": ((d[:, 0] <= t).float().mean(1) + (d[:, -1] <= t).float().mean(1)
                         + (d[:, :, 0] <= t).float().mean(1) + (d[:, :, -1] <= t).float().mean(1)) / 4,
    }
    return out


def fuse_and_check(T, H, C, S, recall_min: float = 0.97, iou_min: float = 0.5) -> dict[str, torch.Tensor]:
    """F = C | (H & S); if recall of S on C < recall_min or IoU(S,T) < iou_min the frame falls back to F = C."""
    B = T.shape[0]
    f = lambda x: x.reshape(B, -1)
    Tc, Cc, Sc, Hc = f(T), f(C), f(S), f(H)
    nC = Cc.sum(1)
    nS = Sc.sum(1)
    recall = torch.where(nC > 0, (Sc & Cc).sum(1) / nC.clamp_min(1), torch.ones_like(nC, dtype=torch.float32))
    inter = (Sc & Tc).sum(1)
    union = (Sc | Tc).sum(1)
    iou = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union, dtype=torch.float32))
    fallback = (recall < recall_min) | (iou < iou_min)
    Fm = C | (H & S)
    Fm = torch.where(fallback[:, None, None], C, Fm)
    hs = (Hc & Sc).sum(1)
    nH = Hc.sum(1)
    leak = (Sc & ~Tc).sum(1) / nS.clamp_min(1)
    return {
        "F": Fm,
        "recall_S_C": recall,
        "iou_S_T": iou,
        "fallback": fallback,
        "hole_kept_frac": torch.where(nH > 0, hs / nH.clamp_min(1), torch.zeros_like(nH, dtype=torch.float32)),
        "s_leak_frac": leak,
        "f_frac": f(Fm).float().mean(1),
    }


def packbits_gpu(m: torch.Tensor) -> torch.Tensor:
    """(N,H,W) bool -> (N,H,ceil(W/8)) uint8, identical to np.packbits(axis=-1, bitorder='big')."""
    N, H, W = m.shape
    W8 = math.ceil(W / 8) * 8
    x = F.pad(m.to(torch.uint8), (0, W8 - W)).reshape(N, H, W8 // 8, 8)
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=m.device)
    return (x * w).sum(-1, dtype=torch.uint8)


def unpackbits_gpu(p: torch.Tensor, W: int) -> torch.Tensor:
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=p.device)
    x = (p[..., None] & w) > 0
    return x.reshape(*p.shape[:-1], -1)[..., :W]


def letterbox_coverage(m: torch.Tensor, out: int = 256, grid: int = 16) -> torch.Tensor:
    """(N,H,W) bool -> centre-padded to a square (mask padded with 0) -> area-resampled to out x out -> grid x grid token coverage (N,g,g)."""
    _N, H, W = m.shape
    S = max(H, W)
    top, left = (S - H) // 2, (S - W) // 2
    x = F.pad(m[:, None].float(), (left, S - W - left, top, S - H - top))
    x = F.interpolate(x, size=(out, out), mode="area")
    return F.avg_pool2d(x, out // grid)[:, 0]


def prompt_from_C(C: torch.Tensor, n_points: int = 4, erode_frac: float = 0.03) -> dict:
    """On C (H,W) bool, take the bbox and positive points after erosion (farthest-point sampling, starting near the deepest eroded point)."""
    Hh, Ww = C.shape
    ys, xs = torch.nonzero(C, as_tuple=True)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    r = max(1, round(erode_frac * min(Hh, Ww)))
    core = C[None]
    depth_mask = core
    for _ in range(12):
        nxt = binary_erode(depth_mask, r)
        if nxt.sum() < max(20, 0.05 * C.sum()):
            break
        depth_mask = nxt
    pts_y, pts_x = torch.nonzero(depth_mask[0], as_tuple=True)
    P = torch.stack([pts_x, pts_y], 1).float()
    cen = P.mean(0, keepdim=True)
    sel = [int(torch.argmin(((P - cen) ** 2).sum(1)))]
    dmin = ((P - P[sel[0]]) ** 2).sum(1)
    for _ in range(n_points - 1):
        j = int(torch.argmax(dmin))
        if dmin[j] <= 0:
            break
        sel.append(j)
        dmin = torch.minimum(dmin, ((P - P[j]) ** 2).sum(1))
    pts = [[float(P[j, 0]) + 0.5, float(P[j, 1]) + 0.5] for j in sel]
    return {"box": box, "points": pts, "erode_px": r, "core_area": int(depth_mask.sum())}


def dilate4(m: torch.Tensor, r: int) -> torch.Tensor:
    """4-connected (cross) dilation r times = Manhattan distance <= r. m (B,H,W) bool."""
    x = m
    for _ in range(r):
        x = x | _shift(x, 1, 0, False) | _shift(x, -1, 0, False) | _shift(x, 0, 1, False) | _shift(x, 0, -1, False)
    return x


def fuse_and_check_v2(T, H, C, S, d, recall_min: float = 0.97, iou_min: float = 0.5, erode_px: int = 2,
                      adj_px: int = 3, add_max_frac: float = 0.30, t: int = NEAR_WHITE) -> dict[str, torch.Tensor]:
    """Rule v2:
    R1: recall(S, C eroded by erode_px) < recall_min or IoU(S,T) < iou_min -> the frame falls back to F = C;
    R2: on non-fallback frames, 4-connected blobs of near-white pixels (d <= t) in S \\ T are merged into F if they
        intersect the 4-connected adj_px dilation of C;
        guard: if the merged area > add_max_frac x |T| the frame merges nothing and records r2_guard (flagged for
        review at spin level).
    F = C | (H & S) | ADD (non-fallback frames); fallback frames F = C."""
    B = T.shape[0]

    def f(x):
        return x.reshape(B, -1)

    Ce = binary_erode(C, erode_px)
    nCe = f(Ce).sum(1)
    recall_e = torch.where(nCe > 0, f(S & Ce).sum(1) / nCe.clamp_min(1), torch.ones_like(nCe, dtype=torch.float32))
    nC = f(C).sum(1)
    recall = torch.where(nC > 0, f(S & C).sum(1) / nC.clamp_min(1), torch.ones_like(nC, dtype=torch.float32))
    inter, union = f(S & T).sum(1), f(S | T).sum(1)
    iou = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union, dtype=torch.float32))
    fallback = (recall_e < recall_min) | (iou < iou_min)
    cand = S & ~T & (d <= t)
    seeds = cand & dilate4(C, adj_px)
    add = reach_from_seeds(cand, seeds, connectivity=4)
    nT = f(T).sum(1)
    add_area = f(add).sum(1)
    add_frac = add_area / nT.clamp_min(1)
    guard = add_frac > add_max_frac
    use_add = ~fallback & ~guard
    Fm = C | (H & S)
    Fm = Fm | (add & use_add[:, None, None])
    Fm = torch.where(fallback[:, None, None], C, Fm)
    nH = f(H).sum(1)
    nS = f(S).sum(1)
    return {
        "F": Fm,
        "recall_S_C": recall,
        "recall_S_Cerode": recall_e,
        "iou_S_T": iou,
        "fallback": fallback,
        "hole_kept_frac": torch.where(nH > 0, f(H & S).sum(1) / nH.clamp_min(1), torch.zeros_like(nH, dtype=torch.float32)),
        "s_leak_frac": f(S & ~T).sum(1) / nS.clamp_min(1),
        "r2_add_frac": torch.where(use_add, add_frac, torch.zeros_like(add_frac)),
        "r2_cand_frac": add_frac,
        "r2_guard": guard & ~fallback,
        "f_frac": f(Fm).float().mean(1),
    }
