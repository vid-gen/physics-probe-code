#!/usr/bin/env python
"""B3 Genesis extraction for ltx25_22b -- scripts/genesis/ew/run_ew.py with only the model layer swapped.

Shared pipeline unchanged (mass_probe.genesis.{data,pool,store}): manifest 1,332 episodes, layout "native"
(prefix 33 / 17 frames as-is, data.native_indices), size 384, masks only for pooling, store layout
features/genesis/<row>/<group>/<episode>.npz with axis "sigma outer, layer inner", keys <mode>_{target,global,delta}
+ <mode>_source_indices, protocol file feature_protocol_<group>.json (store.write_protocol), per-episode
idempotence (store.is_done), SIGTERM/SIGINT -> finish the current episode then exit (store.StopFlag).

LTX-specific (plan §3.4 / §9): 48 blocks (blocks.0..47), D = 4096; token grid 384/32 = 12 x 12;
time groups (VAE 8x, first frame alone): latent 0 <-> [0], latent f <-> [8f-7 .. 8f] -> 33 frames: 5 latent frames,
17 frames (gravity): 3; mask weights = pool.mask_weights(m, (12,12), groups); delta = pool.delta_split_wan(T')
(skip latent 0, halves of 1..K: 33f -> [1,2] vs [3,4]; 17f -> [1] vs [2]); RoPE fps = (prefix-1)/observation_seconds
= 32 (Genesis renders 32 fps) -- plan §9.7.  pid file in diffusion_encoder/logs/h3_ltx25/pids/ (the genesis log
directory is not ours to write); the shared genesis execution-log resume block is NOT touched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
C = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), "dinov3/core"))
ROOT = C.parent.parent
for p in (str(C / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))

sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'dinov3/core/scripts/h3_ltx25/ltx'))
import vstore as tstore
import ltx25_core as LC
from mass_probe.genesis import data as D, pool as P, store as S

ROW = "ltx25_22b"
SIZE = 384
PID_DIR = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), "reverse_view_and_material_controls/reverse_viewpoint/pids"))
T_OF = dict(zip(LC.SIGMA_NAMES, LC.SIGMA_T))


def time_groups_ltx(frames: int) -> list[list[int]]:
    return LC.latent_frame_groups(frames)


def episode_fps(row: dict) -> float:
    return float((int(row["prefix_frames"]) - 1) / float(row["observation_seconds"]))


def protocol(group, modes, sigma_mode, ex_desc, layers, tiny) -> dict:
    files = {p: D.file_sha(C / p) for p in ["scripts/h3_ltx25/ltx/ltx25_core.py", "scripts/h3_ltx25/ltx/run_genesis.py",
                                            "src/mass_probe/genesis/data.py", "src/mass_probe/genesis/pool.py",
                                            "src/mass_probe/features/wan_backbone.py"]}
    sel = None
    if sigma_mode == "selected":
        sel = dict(file=str(S.SELECTED_SIGMA), per_task=json.loads(S.SELECTED_SIGMA.read_text())[ROW])
    return dict(
        model=ROW, executor="S1-LTX", group=group, modes=modes, wan_template="scripts/genesis/ew/run_ew.py",
        layout="native", n=None, size=SIZE, frames_rule="prefix 33/17 frames as-is (data.native_indices)",
        sigma_grid=S.SIGMA_GRID, sigma_mode=sigma_mode, selected_sigma_source=sel,
        noise="flow x=(1-s)x0+s*eps, s=t/1000 (model t=1000s inside LTX), K=4 seeds 1000..1003 frame-sequential CPU randn "
              "(wan_backbone.frame_sequential_noise), K-mean of fp32 token maps then pooling; s=0 single forward",
        noise_seeds=list(S.NOISE_SEEDS), layers=layers, axis="sigma outer, layer inner (store.make_axis)",
        hook="transformer_blocks[i] output[0].x (video stream, before norm_out)",
        dtype="transformer bf16 weights + bf16 activations (official); VAE fp32; pooling fp32; stored fp32",
        pixel_norm="x01*2-1", token_grid=f"(1+(T-1)/8) x {SIZE // 32} x {SIZE // 32}",
        time_groups="LTX causal VAE: latent0<->[0], latent f<->[8f-7..8f]",
        pooling="pool.pool_tokens target/global/delta; w = pool.mask_weights(m, (12,12), time_groups_ltx(T)); "
                "delta = pool.delta_split_wan(T')",
        rope_fps="(prefix_frames-1)/observation_seconds per episode (= 32)", audio="None",
        conditioning="empty prompt (official PromptEncoder, cached)",
        backbone={k: v for k, v in ex_desc.items() if k != "load_seconds"}, code_sha256=files,
        torch=torch.__version__, tiny=bool(tiny),
    )


class Encoder:
    def __init__(self, device: str, tiny: bool):
        self.core = LC.LTXVideoCore(device="cpu", blocks=None, tiny=tiny)
        dev = torch.device(device)
        c = self.core
        c.model.to(dev)
        c.vae.to(dev)
        c.context = c.context.to(dev)
        if c.audio_context is not None:
            c.audio_context = c.audio_context.to(dev)
        c.device = dev
        c._noise_cache.clear()
        torch.cuda.empty_cache()
        self.n = self.core.n_blocks
        self.gh = SIZE // LC.S_STRIDE

    @torch.no_grad()
    def encode(self, x: torch.Tensor, m: torch.Tensor, sigma_names: list[str], fps: float):
        T = x.shape[0]
        w = P.mask_weights(m, (self.gh, self.gh), time_groups_ltx(T))
        split = P.delta_split_wan(w.shape[0])
        w = w.to(self.core.device)
        vals = {}

        def cb(s, maps):
            res = {k: [] for k in ("target", "global", "delta")}
            for i in range(self.n):
                z = maps[i][0].permute(1, 2, 3, 0)
                r = P.pool_tokens(z, w, split)
                for k in res:
                    res[k].append(r[k])
            vals[f"t{int(round(1000 * s))}"] = {k: np.stack(v) for k, v in res.items()}

        video = (x.permute(1, 0, 2, 3)[None].to(self.core.device, torch.float32) * 2.0 - 1.0)
        lat = self.core.encode_video(video)
        self.core.features_from_latents(lat, [T_OF[s] / 1000 for s in sigma_names], fps=fps, callback=cb)
        return {k: np.concatenate([vals[s][k] for s in sigma_names], 0).astype("float32")
                for k in ("target", "global", "delta")}, w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="e0")
    ap.add_argument("--modes", default="ordered")
    ap.add_argument("--sigma", default="all", choices=["all", "selected"])
    ap.add_argument("--rows", default="all", choices=["all", "smoke", "first"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="k/n: episodes i with i %% n == k (independent workers)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--feature-root", default=None, help="override store.FEATURE_ROOT (tests)")
    ap.add_argument("--mem-frac", type=float, default=0)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if args.feature_root:
        S.FEATURE_ROOT = Path(args.feature_root)
    modes = args.modes.split(",")
    k_sh, n_sh = (int(v) for v in args.shard.split("/"))
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"ltx_genesis_{args.group}_{k_sh}of{n_sh}{'_tiny' if args.tiny else ''}"
    pid = PID_DIR / f"{tag}.pid"
    pid.write_text(f"{os.getpid()}\n{time.strftime('%F %T')}\n{' '.join(sys.argv)}\n")
    stop = S.StopFlag()
    rows = D.load_manifest() if args.rows == "all" else D.smoke_rows()
    if args.rows == "first":
        rows = rows[:1]
    rows = [r for i, r in enumerate(rows) if i % n_sh == k_sh]
    if args.limit:
        rows = rows[: args.limit]
    if args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    enc = Encoder(args.device, args.tiny)
    layers = [f"blocks.{i}" for i in range(enc.n)]
    sha_p = S.write_protocol(ROW, protocol(args.group, modes, args.sigma, enc.core.describe(), layers, args.tiny), args.group)
    keys = [f"{md}_{p}" for md in modes for p in ("target", "global", "delta")]
    done0, total = S.progress(ROW, rows, args.group, sha_p, keys)
    print(f"[ltx-genesis] group={args.group} modes={modes} sigma={args.sigma} shard={args.shard} protocol_sha={sha_p} "
          f"done={done0}/{total} feature_root={S.FEATURE_ROOT}", flush=True)
    t_start = time.time()
    n_new, peak = 0, 0.0
    cuda = enc.core.device.type == "cuda"
    for row in rows:
        path = S.episode_path(ROW, row, args.group)
        if S.is_done(path, row, sha_p, keys):
            continue
        sig = list(LC.SIGMA_NAMES) if args.sigma == "all" else [S.selected_sigma(ROW, row["task"])]
        assert all(s in LC.SIGMA_NAMES for s in sig), sig
        axis = S.make_axis(layers, sig)
        rgb, mask, _vsha = D.load_visible(row)
        arrays = {}
        te = time.time()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for md in modes:
            idx = D.frame_indices(len(rgb), md, "native", 32)
            x, m = D.prepare(rgb, mask, idx, SIZE)
            feats, _w = enc.encode(x, m, sig, episode_fps(row))
            for k, v in feats.items():
                arrays[f"{md}_{k}"] = v
            arrays[f"{md}_source_indices"] = idx
        S.save_episode(path, row, arrays, sha_p, axis)
        if cuda:
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        n_new += 1
        done = done0 + n_new
        el = time.time() - t_start
        if n_new % 20 == 1 or done == total:
            print(f"[ltx-genesis] {done}/{total} {row['episode_id']} {time.time() - te:.2f}s/ep avg {el / n_new:.2f}s "
                  f"peak {peak:.2f}GB eta {(total - done) * el / n_new / 60:.1f} min", flush=True)
        if stop.requested:
            print(f"[ltx-genesis] stop requested (signal {stop.signal}); exit after {row['episode_id']}", flush=True)
            return 143
    done, total = S.progress(ROW, rows, args.group, sha_p, keys)
    print(f"[ltx-genesis] END {done}/{total} new={n_new} wall={time.time() - t_start:.0f}s peak={peak:.2f}GB", flush=True)
    if done == total:
        print("[ltx-genesis] COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
