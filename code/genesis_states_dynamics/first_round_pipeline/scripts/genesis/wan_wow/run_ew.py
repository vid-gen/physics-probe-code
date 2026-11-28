"""the pipeline Genesis extraction driver (wan21_1p3b / wan21_1p3b_256_17f / wow_1p3b / wow_1p3b_i2v).

Data reading / index layout / mask weights / pooling / storage / pause-resume = the pipeline shared pipeline
(mass_probe.genesis.{data,pool,store}); this file only wires the the pipeline model adapter (wan_genesis.py) to it.

Usage (S1 E0, ordered, all 5 sigma):
  python run_ew.py --row wan21_1p3b --group e0 --modes ordered
S1 E1/E2 (selected sigma per task from logs/genesis/selected_sigma.json, all 30 layers):
  python run_ew.py --row wan21_1p3b --group e12 --modes static,terminal,shuffle,reverse --sigma selected
Idempotent per episode (store.is_done: episode_id / video_sha / protocol_sha / keys); SIGTERM/SIGINT ->
finish the current episode, then exit.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wan_genesis import MODEL_ROWS, N_BLOCKS, SIGMA_NAMES, SIGMA_T, GenesisWan
from mass_probe.genesis import data as D, pool as P, store as S

ROOT = Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + ""))
C = ROOT / "first_round"
EXEC_LOG = ROOT / "diffusion_encoder/logs/genesis_execution_log.md"
EW_DIR = ROOT / "diffusion_encoder/logs/genesis/wanwow"
LAYERS = [f"blocks.{i}" for i in range(N_BLOCKS)]
T_OF = dict(zip(SIGMA_NAMES, SIGMA_T))


def sha(p) -> str:
    return D.file_sha(p)


def checkpoint_info(row: str) -> dict:
    if MODEL_ROWS[row]["kind"] == "wan":
        man = json.loads((C / "env_setup/weights_manifest_wan.json").read_text())
        files = {k: v["sha256"] for k, v in man["files"].items() if k.startswith(("transformer/", "vae/"))}
        return dict(source="Wan-AI/Wan2.1-T2V-1.3B-Diffusers (modelscope, master)", local_dir=man["local_dir"],
                    sha256_from_manifest=files, verified_this_round="logs/genesis/wanwow/sha_wan_result.json all_match")
    man = json.loads((C / "env_setup/weights_manifest_wow.json").read_text())
    vae = json.loads((C / "env_setup/weights_manifest_wan.json").read_text())
    return dict(source="X-Humanoid/WoW-1-Wan-1.3B-2M@2a35e8dd WoW_video_dit.pt -> converted diffusers (in_channels 36)",
                wow_video_dit_pt=man["files"]["WoW_video_dit.pt"]["sha256"],
                converted_transformer=man["converted_files"][
                    "converted/wow_1p3b_2m_ptdit_diffusers/transformer/diffusion_pytorch_model.safetensors"]["sha256"],
                vae={k: v["sha256"] for k, v in vae["files"].items() if k.startswith("vae/")},
                verified_this_round="logs/genesis/wanwow/dl_wow_result.json + prepare_wow_result.json")


def layout_of(row: str, layout_arg: str | None) -> tuple[str, int]:
    cfg = MODEL_ROWS[row]
    if cfg["frames"] == 17:
        return "sampled", 17
    return (layout_arg or "native"), 32


def protocol(row: str, group: str, layout: str, n: int, sigma_mode: str, modes: list[str], ex_desc: dict) -> dict:
    cfg = MODEL_ROWS[row]
    files = {p: sha(C / p) for p in ["scripts/genesis/wan_wow/wan_genesis.py", "src/mass_probe/features/wan_backbone.py",
                                    "src/mass_probe/features/wow_backbone.py", "src/mass_probe/features/diffusion_backbone.py",
                                    "src/mass_probe/genesis/data.py", "src/mass_probe/genesis/pool.py"]}
    sel = None
    if sigma_mode == "selected":
        sel = dict(file=str(S.SELECTED_SIGMA), per_task=json.loads(S.SELECTED_SIGMA.read_text())[row])
    return dict(
        model=row, executor="wanwow", group=group, modes=modes, row_cfg=cfg,
        layout=layout, n=(n if layout == "sampled" else None), size=cfg["size"],
        frames_rule={"native": "prefix 33/17 frames as-is (data.native_indices)",
                     "padfirst": "32 baseline-sampled frames + first frame prepended -> 33 (data.padfirst_indices)",
                     "sampled": f"np.rint(np.linspace(0,prefix-1,{n})) (data.source_indices n={n})"}[layout],
        sigma_grid=S.SIGMA_GRID, sigma_mode=sigma_mode, selected_sigma_source=sel,
        noise="flow x=(1-s)x0+s*eps, s=t/1000, timestep=1000*s, K=4 seeds 1000..1003 frame-sequential CPU randn "
              "(wan_backbone.frame_sequential_noise), K-mean of fp32 token maps then pooling; s=0 single forward",
        noise_seeds=list(S.NOISE_SEEDS), layers=LAYERS, axis="sigma outer, layer inner (store.make_axis)",
        hook="blocks[i] output (before norm_out), i=0..29", dtype="DiT bf16 weights + bf16 autocast; VAE fp32; pooling fp32; stored fp32",
        pixel_norm="x01*2-1", y_mode=cfg["y_mode"], token_grid=f"(1+(T-1)/4) x {cfg['size']//16} x {cfg['size']//16}",
        pooling="pool.pool_tokens target/global/delta; w = pool.mask_weights(m, grid, pool.time_groups_wan(T)); "
                "delta = pool.delta_split_wan(T')",
        checkpoint=checkpoint_info(row), code_sha256=files,
        extractor_conditioning=ex_desc.get("conditioning"), video_y_definition=ex_desc.get("video_y_definition"),
        torch=torch.__version__,
    )


class Encoder:
    def __init__(self, row: str):
        self.row = row
        self.m = GenesisWan(row)
        self.gh = self.m.size // 16

    @torch.no_grad()
    def encode(self, x: torch.Tensor, m: torch.Tensor, sigma_names: list[str]) -> dict[str, np.ndarray]:
        """x (T,3,S,S) [0,1]; m (T,S,S). -> {'target'|'global'|'delta': (len(sigma)*30, 1536) f32} (sigma outer)."""
        T = x.shape[0]
        w = P.mask_weights(m, (self.gh, self.gh), P.time_groups_wan(T))
        split = P.delta_split_wan(w.shape[0])
        w = w.to(self.m.device)
        vals = {t: None for t in sigma_names}

        def cb(t, maps):
            res = {k: [] for k in ("target", "global", "delta")}
            for i in range(N_BLOCKS):
                z = maps[i][0].permute(1, 2, 3, 0)
                r = P.pool_tokens(z, w, split)
                for k in res:
                    res[k].append(r[k])
            vals[f"t{t}"] = {k: np.stack(v) for k, v in res.items()}

        self.m.run(x.permute(1, 0, 2, 3)[None], [T_OF[s] for s in sigma_names], cb)
        return {k: np.concatenate([vals[s][k] for s in sigma_names], 0).astype("float32") for k in ("target", "global", "delta")}, w


BEGIN, END = "<!-- wanwow RESUME BEGIN -->", "<!-- wanwow RESUME END -->"


def update_resume_block(text_block: str) -> bool:
    """Replace the the pipeline resume block inside '## the pipeline' (atomic, mtime-checked; never touches other sections)."""
    for _ in range(5):
        try:
            st = EXEC_LOG.stat()
            src = EXEC_LOG.read_text(encoding="utf-8")
            if BEGIN not in src or END not in src:
                return False
            new = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _m: BEGIN + "\n" + text_block.rstrip() + "\n" + END,
                         src, count=1, flags=re.S)
            tmp = EXEC_LOG.with_name(EXEC_LOG.name + ".ew.tmp")
            tmp.write_text(new, encoding="utf-8")
            with open(EW_DIR / ".resume.lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                if EXEC_LOG.stat().st_mtime_ns != st.st_mtime_ns or EXEC_LOG.read_text(encoding="utf-8") != src:
                    tmp.unlink(missing_ok=True)
                    time.sleep(1)
                    continue
                os.replace(tmp, EXEC_LOG)
            return True
        except Exception as e:
            print("[resume-block] update failed:", e, flush=True)
            return False
    return False


def combined_resume_block(task_name: str, done: int, total: int) -> str:
    """Resume block covering both the pipeline chains (e0 and e12) with per-row npz counts."""
    L = (os.environ.get('OUTPUT_ROOT', '<OUTPUT_ROOT>') + "/first_round_logs/logs/genesis")
    lines = []
    for g, rows in (("e0", list(MODEL_ROWS)), ("e12", ["wan21_1p3b", "wow_1p3b", "wow_1p3b_i2v"])):
        parts = []
        for r in rows:
            d = S.feature_dir(r, g)
            nn = sum(1 for p in d.iterdir() if p.name.endswith(".npz")) if d.is_dir() else 0
            parts.append(f"{r} {nn}/1332")
        lines.append(f"{g}: " + "，".join(parts))
    return (f"**恢复命令（wanwow，自动更新 {time.strftime('%Y-%m-%d %H:%M:%S')}；写入者 {task_name} {done}/{total}）**\n"
            + "\n".join(f"- 进度 {x}" for x in lines) + "\n"
            + "- env：wan 行 ~/miniforge3/envs/spins_wan，WoW 行 ~/miniforge3/envs/wow_probe；GPU：CUDA_VISIBLE_DEVICES=0（链脚本内已设）\n"
            + "```bash\n"
            + f"# 先确认没在跑：cat {L}/pids/stage_W_s1_e0_chain.pid {L}/pids/stage_W_s1_e12_chain.pid | xargs -r ps -p\n"
            + f"nohup {L}/wanwow/run_s1_e0.sh > {L}/stage_W_s1_e0_chain.log 2>&1 & echo $! > {L}/pids/stage_W_s1_e0_chain.pid\n"
            + f"nohup {L}/wanwow/run_s1_e12.sh > {L}/stage_W_s1_e12_chain.log 2>&1 & echo $! > {L}/pids/stage_W_s1_e12_chain.pid   # 自动等 selected_sigma.json\n"
            + "# WoW 两行（wow_1p3b、wow_1p3b_i2v 的 e0+e12）在 Slurm <node> 1 卡（job <id> 起）：cd <slurm_dir>/genesis_ew && sbatch genesis_ew_wow.slurm（幂等；先 squeue -u $USER 确认无同名作业；--time 须保证 10-13 03:00 前结束）\n"
            + "# 本机 GPU 0 只跑 wan21_1p3b e12；不要在本机跑 WoW 行（避免两处并发写同一 episode）；run_s1_wow_local.sh 仅作备用\n"
            + f"# 暂停：scancel <WoW jobid>；本机 kill -TERM $(cat {L}/pids/stage_W_s1_e12_chain.pid)（完成当前 episode 后退出；幂等续跑）\n"
            + "```")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True, choices=list(MODEL_ROWS))
    ap.add_argument("--group", default="e0")
    ap.add_argument("--modes", default="ordered")
    ap.add_argument("--layout", default=None, choices=["native", "padfirst"])
    ap.add_argument("--sigma", default="all", choices=["all", "selected"])
    ap.add_argument("--rows", default="all", choices=["all", "smoke"])
    ap.add_argument("--task-name", default=None, help="pid/log name (default: <row>_<group>)")
    ap.add_argument("--resume-cmd", default="", help="command line to print in the resume block")
    args = ap.parse_args()
    torch.set_num_threads(4)
    modes = args.modes.split(",")
    layout, n = layout_of(args.row, args.layout)
    if layout == "sampled":
        assert modes == ["ordered"], "256_17f row: ordered only (plan U10)"
    task_name = args.task_name or f"{args.row}_{args.group}"
    S.write_pid("wanwow", task_name)
    stop = S.StopFlag()
    rows = D.load_manifest() if args.rows == "all" else D.smoke_rows()
    enc = Encoder(args.row)
    sha_p = S.write_protocol(args.row, protocol(args.row, args.group, layout, n, args.sigma, modes, enc.m.describe()), args.group)
    keys = [f"{md}_{p}" for md in modes for p in ("target", "global", "delta")]
    done0, total = S.progress(args.row, rows, args.group, sha_p, keys)
    print(f"[wanwow] row={args.row} group={args.group} modes={modes} layout={layout} n={n} sigma={args.sigma} "
          f"protocol_sha={sha_p} done={done0}/{total}", flush=True)
    t_start = time.time(); last_block = 0.0; n_new = 0; peak = 0.0
    for i, row in enumerate(rows):
        path = S.episode_path(args.row, row, args.group)
        if S.is_done(path, row, sha_p, keys):
            continue
        if args.sigma == "all":
            sig = list(SIGMA_NAMES)
        else:
            sig = [S.selected_sigma(args.row, row["task"])]
            assert sig[0] in SIGMA_NAMES, sig
        axis = S.make_axis(LAYERS, sig)
        rgb, mask, vsha = D.load_visible(row)
        arrays = {}
        te = time.time()
        torch.cuda.reset_peak_memory_stats()
        for md in modes:
            idx = D.frame_indices(len(rgb), md, layout, n)
            x, m = D.prepare(rgb, mask, idx, MODEL_ROWS[args.row]["size"])
            feats, _w = enc.encode(x, m, sig)
            for k, v in feats.items():
                arrays[f"{md}_{k}"] = v
            arrays[f"{md}_source_indices"] = idx
        S.save_episode(path, row, arrays, sha_p, axis)
        torch.cuda.synchronize(); peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        n_new += 1
        done = done0 + n_new
        el = time.time() - t_start
        if n_new % 20 == 1 or done == total:
            print(f"[wanwow] {done}/{total} {row['episode_id']} {time.time()-te:.2f}s/ep avg {el/n_new:.2f}s peak {peak:.2f}GB "
                  f"eta {(total-done)*el/n_new/60:.1f} min", flush=True)
        if time.time() - last_block > 1800 or done == total:
            last_block = time.time()
            blk = combined_resume_block(task_name, done, total)
            update_resume_block(blk)
        if stop.requested:
            print(f"[wanwow] stop requested (signal {stop.signal}); exiting after {row['episode_id']} at {done}/{total}", flush=True)
            break
    done, total = S.progress(args.row, rows, args.group, sha_p, keys)
    print(f"[wanwow] END row={args.row} group={args.group} {done}/{total} new={n_new} wall={time.time()-t_start:.0f}s peak={peak:.2f}GB", flush=True)
    if done == total:
        print("[wanwow] COMPLETE", flush=True)


if __name__ == "__main__":
    main()
