#!/usr/bin/env python
""" Genesis driver for minimax_h3 (template: scripts/genesis/wan_wow/run_ew.py, row wan21_1p3b; only the model layer differs).

Shared Genesis pipeline, unchanged (mass_probe.genesis.{data,pool,store}): manifest (1,332 episodes), visible prefix
(33 frames; gravity 17), layout "native" (data.native_indices), data.prepare at 384, mask_weights / pool_tokens
(target / global / delta), store.save_episode / is_done / write_protocol, feature axis "t<σ>/blocks.<i>" (sigma outer).

Model layer (h3_core.H3Encoder): the T-frame clip is padded with its last frame to 17n+5 (33 -> 39, 17 -> 22) for the
VAE; latent frames made only of padding are dropped (33 -> latents 0..9, 17 -> 0..4); all 50 blocks hooked;
token grid 12x12 at 384 (wan 24x24).  Mask time groups = the H3 VAE latent groups (latent 5c <-> frame 17c,
latent 5c+j <-> frames 17c+4(j-1)+1..17c+4j; the padded mask repeats the last frame, so latent 9 of a 33-frame clip
averages frames 30,31,32,32); delta split in pixel time = wan's (early frames 1..16 -> latents 1..4, late 17..32 ->
latents 5..9).

Usage (env v2f_diffusion, cwd first_round, PYTHONPATH=src):
  python scripts/minimax_h3/run_genesis.py --group e0 --modes ordered --part 0/2
  python scripts/minimax_h3/run_genesis.py --group e12 --modes static,terminal,shuffle,reverse --sigma selected
  # CPU structure test: --tiny --device cpu --rows smoke --limit 2 --group cputest
Idempotent per episode (store.is_done); SIGTERM -> finish the current episode, then exit; pid file in
diffusion_encoder/logs/h3_ltx25/pids/.  Output: features/genesis/minimax_h3/<group>/<episode>.npz
(+ feature_protocol_<group>.json = protocol).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import h3_core as H
from mass_probe.genesis import data as D, pool as P, store as S

ROW = "minimax_h3"
SIZE = 384
SIGMA_NAMES = list(S.SIGMA_GRID)


def protocol(row: str, group: str, layout: str, sigma_mode: str, modes: list[str], n_blocks: int, tiny: bool) -> dict:
    layers = [f"blocks.{i}" for i in range(n_blocks)]
    frames = {
        "layout": layout, "rule": "prefix 33/17 frames as-is (data.native_indices)", "size": SIZE,
        "pad": "last frame repeated to 17n+5 for the VAE: 33->39, 17->22",
        "kept_latents": {"33": H.kept_latents(33), "17": H.kept_latents(17)},
        "time_groups": {"33": H.kept_groups(33), "17": H.kept_groups(17)},
        "mask_frames": "mask padded like the video (last frame repeated) up to max(kept group)+1 frames",
        "delta_split": {"33": H.delta_split(33), "17": H.delta_split(17)},
    }
    sel = None
    if sigma_mode == "selected":
        import json

        sel = dict(file=str(S.SELECTED_SIGMA), per_task=json.loads(S.SELECTED_SIGMA.read_text())[row])
    files = [HERE / "h3_core.py", HERE / "run_genesis.py", REPO / "src/mass_probe/genesis/data.py",
             REPO / "src/mass_probe/genesis/pool.py", REPO / "src/mass_probe/genesis/store.py"]
    return H.base_protocol("genesis", frames, list(S.SIGMA_GRID.values()), range(n_blocks), tiny=tiny, extra=dict(
        model=row, group=group, modes=modes, sigma_keys=SIGMA_NAMES, sigma_mode=sigma_mode, selected_sigma_source=sel,
        layers=layers, axis="sigma outer, layer inner (store.make_axis)",
        pooling="pool.pool_tokens target/global/delta; w = pool.mask_weights(m_pad, (12,12), h3 kept time groups); "
                "delta = h3_core.delta_split (pixel-time halves = wan)",
        token_grid=f"F_kept x {SIZE // H.PIXEL_STRIDE} x {SIZE // H.PIXEL_STRIDE}", pixel_norm="ImageNet on x01",
        checkpoint_files=H.weights_info() if not tiny else "tiny", code_sha256=H.code_sha(files),
        torch=torch.__version__))


class Encoder:
    def __init__(self, device: str, tiny: bool, precompute_adaln: bool):
        self.m = H.H3Encoder(device=device, tiny=tiny, precompute_adaln=precompute_adaln)
        self.gh = SIZE // H.PIXEL_STRIDE
        self.n_blocks = self.m.n_blocks

    @torch.no_grad()
    def encode(self, x: torch.Tensor, m: torch.Tensor, sigma_names: list[str]) -> dict[str, np.ndarray]:
        """x (T,3,S,S) [0,1]; m (T,S,S). -> {'target'|'global'|'delta': (len(sigma)*L, 5376) f32} (sigma outer)."""
        T = x.shape[0]
        ta = H.aligned_frames(T)
        m_pad = H.pad_last(m, ta, dim=0)[: H.frames_covered(T)]
        w = P.mask_weights(m_pad, (self.gh, self.gh), H.kept_groups(T)).to(self.m.device)
        split = H.delta_split(T)
        vals: dict = {s: {k: [None] * self.n_blocks for k in S.POOLS} for s in sigma_names}
        name_of = {S.SIGMA_GRID[s]: s for s in sigma_names}

        def cb(sigma, i, z):
            r = P.pool_tokens(z[0].permute(1, 2, 3, 0), w, split)
            for k in S.POOLS:
                vals[name_of[sigma]][k][i] = r[k]

        self.m.run(x.permute(1, 0, 2, 3)[None], [S.SIGMA_GRID[s] for s in sigma_names], callback=cb)
        return {k: np.concatenate([np.stack(vals[s][k]) for s in sigma_names], 0).astype("float32") for k in S.POOLS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="e0")
    ap.add_argument("--modes", default="ordered")
    ap.add_argument("--layout", default="native", choices=["native"])
    ap.add_argument("--sigma", default="all", choices=["all", "selected"])
    ap.add_argument("--rows", default="all", choices=["all", "smoke"])
    ap.add_argument("--part", default="0/1", help="k/n: episodes with index %% n == k (static split for 2 GPUs)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tiny", action="store_true", help="CPU structure test: random tiny model, row minimax_h3_tiny")
    ap.add_argument("--precompute-adaln", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    row = ROW + ("_tiny" if args.tiny else "")
    store_model = ROW
    if args.tiny and args.group in ("e0", "e12"):
        raise SystemExit("--tiny needs a test group name (e.g. cputest)")
    modes = args.modes.split(",")
    k, n = (int(v) for v in args.part.split("/"))
    pidf = H.pid_file(f"genesis_{row}_{args.group}_{k}of{n}")
    stop = H.StopFlag()
    rows = D.load_manifest() if args.rows == "all" else D.smoke_rows()
    rows = [r for i, r in enumerate(rows) if i % n == k]
    if args.limit:
        rows = rows[: args.limit]
    n_blocks = H.TINY_TRANSFORMER["num_layers"] if args.tiny else H.N_BLOCKS
    layers = [f"blocks.{i}" for i in range(n_blocks)]
    sha_p = S.write_protocol(store_model, protocol(row, args.group, args.layout, args.sigma, modes, n_blocks, args.tiny),
                             args.group)
    keys = [f"{md}_{p}" for md in modes for p in S.POOLS]
    done0, total = S.progress(store_model, rows, args.group, sha_p, keys)
    print(f"[h3-genesis] row={row} group={args.group} modes={modes} sigma={args.sigma} part={args.part} "
          f"protocol_sha={sha_p} done={done0}/{total}", flush=True)
    if done0 == total:
        print("[h3-genesis] COMPLETE (nothing to do; model not loaded)", flush=True)
        pidf.unlink(missing_ok=True)
        return 0
    enc = Encoder(args.device, args.tiny, args.precompute_adaln)
    assert enc.n_blocks == n_blocks
    t_start = time.time(); n_new = 0; peak = 0.0
    cuda = enc.m.device.type == "cuda"
    try:
        for row_ in rows:
            path = S.episode_path(store_model, row_, args.group)
            if S.is_done(path, row_, sha_p, keys):
                continue
            sig = list(SIGMA_NAMES) if args.sigma == "all" else [S.selected_sigma(store_model, row_["task"])]
            axis = S.make_axis(layers, sig)
            rgb, mask, _vsha = D.load_visible(row_)
            arrays = {}
            te = time.time()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            for md in modes:
                idx = D.frame_indices(len(rgb), md, args.layout)
                x, m = D.prepare(rgb, mask, idx, SIZE)
                feats = enc.encode(x, m, sig)
                for kk, v in feats.items():
                    arrays[f"{md}_{kk}"] = v
                arrays[f"{md}_source_indices"] = idx
            S.save_episode(path, row_, arrays, sha_p, axis)
            if cuda:
                torch.cuda.synchronize(); peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
            n_new += 1
            done = done0 + n_new
            el = time.time() - t_start
            if n_new % 20 == 1 or done == total:
                print(f"[h3-genesis] {done}/{total} {row_['episode_id']} T={len(rgb)} {time.time() - te:.2f}s/ep "
                      f"avg {el / n_new:.2f}s peak {peak:.2f}GB eta {(total - done) * el / n_new / 60:.1f} min", flush=True)
            if stop.requested:
                print(f"[h3-genesis] stop (signal {stop.signal}) after {row_['episode_id']} at {done}/{total}", flush=True)
                break
    finally:
        if pidf.exists():
            pidf.unlink()
    done, total = S.progress(store_model, rows, args.group, sha_p, keys)
    print(f"[h3-genesis] END {done}/{total} new={n_new} wall={time.time() - t_start:.0f}s peak={peak:.2f}GB", flush=True)
    if done == total:
        print("[h3-genesis] COMPLETE", flush=True)
    return 143 if stop.requested else 0


if __name__ == "__main__":
    raise SystemExit(main())
