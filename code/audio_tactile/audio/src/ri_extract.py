#!/usr/bin/env python
"""ri_extract.py -- RealImpact probe pipeline, step 2.3: BEATs, random BEATs and log-mel features.

Input outputs/ri/clips_{raw,norm}.npy ((20400, 32000) float32, 16 kHz, 2 s, row order = data/manifest_realimpact_full.csv)
Encoders (loading and forward pass reuse src/common.py / src/extract_features.py):
  beats      : frozen BEATs_iter3_plus_AS2M (common.load_beats(random_init=False))
  beats_rand : randomly initialised BEATs (common.load_beats(random_init=True, seed=0))
  logmel     : 64-bin log-mel, 25 ms / 10 ms, mean + std over time -> 128-d (same parameters as extract_features.logmel_feature,
               computed in batches; compared clip by clip with logmel_feature at start-up)
BEATs: no onset alignment / cropping, the whole 2-s clip is the input, padding mask all False; fbank normalisation = the model's
      global mean / std (BEATs.preprocess fbank_mean=15.41663, fbank_std=6.55582; no per-clip normalisation).
      13 layers (patch embedding + 12 blocks; common.beats_all_layers) x 2 pools:
        pool 0 = mean  (all 96 tokens = 12 time patches x 8 frequency patches)
        pool 1 = onset (time patches 0..2, 24 tokens; patch p covers fbank frames 16p..16p+15,
                 the last frame of p=2 ends at (16*2+15)*10+25 = 495 ms <= 500 ms, i.e. the first 0.5 s)
      token order: the patch-embedding output [B,C,T',F'] is reshaped to T'*F' (time outer) -> time patch of token k = k // 8.
      output outputs/ri/emb_{beats,beats_rand}_{raw,norm}.npy  (20400, 13, 2, 768) float16
logmel output outputs/ri/emb_logmel_{raw,norm}.npy (20400, 128) float32
summary outputs/ri/extract_summary.json
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common
import extract_features as ef

OUT = os.path.join(common.ROOT, "outputs/ri")
N_TIME_PATCH, N_FREQ_PATCH = 12, 8
ONSET_TIME_PATCHES = 3


def run_beats(model, clips, bs, device, log, tag):
    import torch
    n = clips.shape[0]
    out = np.zeros((n, 13, 2, 768), dtype=np.float16)
    stats = dict(max_abs_fp32=0.0, n_inf_fp32=0, n_nan_fp32=0)
    onset_idx = None
    t0 = time.time()
    for s in range(0, n, bs):
        e = min(s + bs, n)
        src = torch.from_numpy(np.ascontiguousarray(clips[s:e])).to(device)
        pad = torch.zeros_like(src, dtype=torch.bool)
        outs, patch_pad = common.beats_all_layers(model, src, pad)
        assert len(outs) == 13
        T = outs[0].shape[1]
        assert T == N_TIME_PATCH * N_FREQ_PATCH, T
        assert not patch_pad.any()
        if onset_idx is None:
            onset_idx = torch.arange(ONSET_TIME_PATCHES * N_FREQ_PATCH, device=device)
        with torch.no_grad():
            H = torch.stack(outs, 1)
            mean_all = torch.stack([common.masked_mean_pool(o, patch_pad) for o in outs], 1)
            onset = H[:, :, onset_idx, :].mean(2)
            P = torch.stack([mean_all, onset], 2).float()
            stats["max_abs_fp32"] = max(stats["max_abs_fp32"], float(P.abs().max()))
            stats["n_inf_fp32"] += int(torch.isinf(P).sum())
            stats["n_nan_fp32"] += int(torch.isnan(P).sum())
        out[s:e] = P.cpu().numpy().astype(np.float16)
        if (s // bs) % 40 == 0:
            log.info(f"{tag}: {e}/{n} ({time.time()-t0:.1f}s)")
    return out, time.time() - t0, stats


def logmel_batch(clips, bs=512):
    import torch, torchaudio
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=common.SR, n_fft=400, win_length=400,
                                               hop_length=160, n_mels=64, power=2.0)
    n = clips.shape[0]
    out = np.zeros((n, 128), dtype=np.float32)
    for s in range(0, n, bs):
        x = torch.from_numpy(np.ascontiguousarray(clips[s:s + bs]))
        with torch.no_grad():
            logm = torch.log(mel(x) + 1e-6)
            out[s:s + bs] = torch.cat([logm.mean(2), logm.std(2)], 1).numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="raw,norm")
    ap.add_argument("--models", default="beats,beats_rand,logmel")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    log = common.get_logger("ri_extract", os.path.join(OUT, "extract.log"))
    versions = args.versions.split(",")
    models = args.models.split(",")
    summ_path = os.path.join(OUT, "extract_summary.json")
    summary = json.load(open(summ_path)) if os.path.exists(summ_path) else {"files": {}}
    summary.update(dict(batch_size=args.batch_size, device=args.device, torch=torch.__version__,
                        cuda_device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        emb_layout="beats: (N, 13 layers [0=patch-embed,1..12], 2 pools [0=mean all 96 tokens, 1=onset first 24 tokens = time patches 0-2, <=0.495 s], 768) float16; logmel: (N,128)=[mean64, std64] float32",
                        fbank_norm="BEATs.preprocess global fbank_mean=15.41663, fbank_std=6.55582 (no per-clip standardization)",
                        random_init="common.load_beats(random_init=True, seed=0)"))
    clips = {v: np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r") for v in versions}

    for m in models:
        if m in ("beats", "beats_rand"):
            model, cfg = common.load_beats(random_init=(m == "beats_rand"), seed=0, device=args.device)
            for v in versions:
                fn = f"emb_{m}_{v}.npy"
                p = os.path.join(OUT, fn)
                if os.path.exists(p):
                    log.info(f"{fn} exists, skip"); continue
                log.info(f"start {fn}")
                arr, dt, st = run_beats(model, clips[v], args.batch_size, args.device, log, fn)
                np.save(p, arr)
                summary["files"][fn] = dict(shape=list(arr.shape), dtype=str(arr.dtype), seconds=round(dt, 1),
                                            nan_count=int(np.isnan(arr).sum()), inf_count=int(np.isinf(arr).sum()),
                                            max_abs_fp32_before_cast=st["max_abs_fp32"],
                                            nan_fp32=st["n_nan_fp32"], inf_fp32=st["n_inf_fp32"])
                log.info(f"{fn}: {summary['files'][fn]}")
                json.dump(summary, open(summ_path, "w"), indent=2)
            del model
            torch.cuda.empty_cache()
        elif m == "logmel":
            for v in versions:
                fn = f"emb_logmel_{v}.npy"
                p = os.path.join(OUT, fn)
                if os.path.exists(p):
                    log.info(f"{fn} exists, skip"); continue
                t0 = time.time()
                arr = logmel_batch(clips[v])
                dt = time.time() - t0
                ref = np.stack([ef.logmel_feature(np.asarray(clips[v][i])) for i in range(8)])
                cons = float(np.abs(ref - arr[:8]).max())
                assert cons < 1e-4, cons
                np.save(p, arr)
                summary["files"][fn] = dict(shape=list(arr.shape), dtype=str(arr.dtype), seconds=round(dt, 1),
                                            nan_count=int(np.isnan(arr).sum()), inf_count=int(np.isinf(arr).sum()),
                                            max_absdiff_vs_extract_features_logmel_feature_first8=cons)
                log.info(f"{fn}: {summary['files'][fn]}")
                json.dump(summary, open(summ_path, "w"), indent=2)
        else:
            raise ValueError(m)
    json.dump(summary, open(summ_path, "w"), indent=2)
    log.info("RI_EXTRACT_DONE")


if __name__ == "__main__":
    main()
