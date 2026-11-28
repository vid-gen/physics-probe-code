#!/usr/bin/env python
"""extract_features.py — Phase 2 feature extraction.

Reads a manifest (columns >= clip_path, object_id, material; optional domain), loads each
audio clip, resamples to 16 kHz mono, aligns to the onset (first frame whose energy exceeds
5% of the peak), crops/zero-pads to a fixed length (default 1.0 s), builds a padding mask,
and extracts three feature families:

  beats_pt   : pretrained BEATs iter3+AS2M, 13 layers, masked mean pool -> layer{k}.npy [N,768]
  beats_rand : same architecture, random init (seed 0), 13 layers               -> [N,768]
  logmel     : 64-bin log-mel (25ms/10ms), time-dim mean+std                     -> [N,128]

Output layout:
  <out_dir>/beats_pt/layer{0..12}.npy
  <out_dir>/beats_rand/layer{0..12}.npy
  <out_dir>/logmel/logmel.npy
  <out_dir>/index.csv          (row-aligned with manifest / npy rows)
  <out_dir>/debug/*.npy        (only with --dump_debug: first 3 preprocessed waveforms)

Resume: if a model's target npy files already exist with the correct N, that model is skipped.

Usage:
  python extract_features.py --manifest <csv> --out_dir <dir> \
      --models beats_pt,beats_rand,logmel [--layers all] [--clip_sec 1.0] \
      [--batch_size 32] [--device cuda] [--dump_debug]
"""
import os
import sys
import csv
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common


def load_mono_16k(path: str):
    """Load audio, average channels to mono, resample to 16 kHz. Returns float32 np.array, orig_sr."""
    import soundfile as sf
    import torch
    import torchaudio.functional as AF
    wav, sr = sf.read(path, always_2d=False)
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav_t = torch.from_numpy(wav.astype(np.float32))
    if sr != common.SR:
        wav_t = AF.resample(wav_t, orig_freq=sr, new_freq=common.SR)
    return wav_t.numpy().astype(np.float32), sr


def frame_energy(wav: np.ndarray, frame_len: int = 400, hop: int = 160):
    """Short-time energy per frame (25ms/10ms @16k)."""
    if len(wav) < frame_len:
        return np.array([float(np.sum(wav.astype(np.float64) ** 2))])
    n_frames = 1 + (len(wav) - frame_len) // hop
    energies = np.empty(n_frames, dtype=np.float64)
    x = wav.astype(np.float64)
    for i in range(n_frames):
        s = i * hop
        fr = x[s:s + frame_len]
        energies[i] = float(np.sum(fr * fr))
    return energies


def find_onset_sample(wav: np.ndarray, frame_len: int = 400, hop: int = 160, thr: float = 0.05) -> int:
    """Onset = start sample of the first frame whose energy exceeds thr * peak energy."""
    en = frame_energy(wav, frame_len, hop)
    peak = float(en.max()) if en.size else 0.0
    if peak <= 0.0:
        return 0
    idx = int(np.argmax(en >= thr * peak))
    return idx * hop


def preprocess_clip(wav16k: np.ndarray, clip_sec: float):
    """Onset-align, then crop/zero-pad to fixed length. Returns (clip float32[L], pad bool[L], onset, valid_len)."""
    target = int(round(clip_sec * common.SR))
    onset = find_onset_sample(wav16k)
    seg = wav16k[onset:onset + target]
    valid_len = int(len(seg))
    clip = np.zeros(target, dtype=np.float32)
    clip[:valid_len] = seg
    pad = np.ones(target, dtype=bool)
    pad[:valid_len] = False
    return clip, pad, onset, valid_len


def logmel_feature(valid_wav: np.ndarray):
    """64-bin log-mel (25ms/10ms @16k), time-dim mean+std -> [128] float32.
    Computed on the valid (unpadded) onset-aligned waveform."""
    import torch
    import torchaudio
    if len(valid_wav) < 400:
        valid_wav = np.pad(valid_wav, (0, 400 - len(valid_wav)))
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=common.SR, n_fft=400, win_length=400, hop_length=160, n_mels=64, power=2.0,
    )
    x = torch.from_numpy(valid_wav.astype(np.float32)).unsqueeze(0)
    m = mel(x).squeeze(0)
    logm = torch.log(m + 1e-6)
    mean = logm.mean(dim=1)
    std = logm.std(dim=1)
    feat = torch.cat([mean, std]).numpy().astype(np.float32)
    return feat


def parse_layers(arg: str, n: int):
    if arg is None or arg == "all":
        return list(range(n))
    return [int(x) for x in arg.split(",") if x.strip() != ""]


def model_outputs_exist(out_dir, model, layers, n_rows):
    if model == "logmel":
        p = os.path.join(out_dir, "logmel", "logmel.npy")
        if not os.path.exists(p):
            return False
        return np.load(p, mmap_mode="r").shape[0] == n_rows
    for k in layers:
        p = os.path.join(out_dir, model, f"layer{k}.npy")
        if not os.path.exists(p):
            return False
        if np.load(p, mmap_mode="r").shape[0] != n_rows:
            return False
    return True


def extract_beats(df, clips_pad, model_name, random_init, layers, batch_size, device, log):
    """Return dict layer_idx -> np.array [N,768]."""
    import torch
    model, cfg = common.load_beats(random_init=random_init, seed=0, device=device)
    n = len(df)
    n_layers = common.n_beats_layers()
    acc = {k: np.zeros((n, cfg.encoder_embed_dim), dtype=np.float32) for k in layers}
    from tqdm import tqdm
    t0 = time.time()
    for start in tqdm(range(0, n, batch_size), desc=f"{model_name}", ncols=80):
        end = min(start + batch_size, n)
        clips = np.stack([clips_pad[i][0] for i in range(start, end)], axis=0)
        pads = np.stack([clips_pad[i][1] for i in range(start, end)], axis=0)
        src = torch.from_numpy(clips).to(device)
        pad = torch.from_numpy(pads).to(device)
        outs, patch_pad = common.beats_all_layers(model, src, pad)
        for k in layers:
            pooled = common.masked_mean_pool(outs[k], patch_pad)
            acc[k][start:end] = pooled.detach().cpu().numpy().astype(np.float32)
    dt = time.time() - t0
    log.info(f"{model_name}: extracted {n} clips x {len(layers)} layers in {dt:.1f}s "
             f"({1000.0*dt/max(n,1):.1f} ms/clip)")
    for k in layers:
        assert not np.isnan(acc[k]).any(), f"NaN in {model_name} layer{k}"
    return acc, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--models", default="beats_pt,beats_rand,logmel")
    ap.add_argument("--layers", default="all", help="'all' or comma list of layer indices (beats only)")
    ap.add_argument("--clip_sec", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dump_debug", action="store_true")
    args = ap.parse_args()

    common.ensure_dirs()
    os.makedirs(args.out_dir, exist_ok=True)
    log = common.get_logger("extract", os.path.join(common.LOGS_DIR, "extract_features.log"))
    import torch
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    log.info(f"device={device} cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES','(all)')}")

    df = common.read_manifest(args.manifest)
    n = len(df)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    layers = parse_layers(args.layers, common.n_beats_layers())
    log.info(f"manifest={args.manifest} n={n} models={models} layers={layers} clip_sec={args.clip_sec}")

    clips_pad = []
    valid_wavs = []
    onset_info = []
    t0 = time.time()
    from tqdm import tqdm
    for i in tqdm(range(n), desc="preprocess", ncols=80):
        path = df.iloc[i]["clip_path"]
        wav16k, orig_sr = load_mono_16k(path)
        clip, pad, onset, valid_len = preprocess_clip(wav16k, args.clip_sec)
        clips_pad.append((clip, pad))
        valid_wavs.append(clip[:valid_len] if valid_len > 0 else clip[:1])
        onset_info.append((onset, valid_len))
    log.info(f"preprocess: {n} clips in {time.time()-t0:.1f}s")

    if args.dump_debug:
        dbg = os.path.join(args.out_dir, "debug")
        os.makedirs(dbg, exist_ok=True)
        info = []
        for i in range(min(3, n)):
            np.save(os.path.join(dbg, f"clip{i}_wave.npy"), clips_pad[i][0])
            np.save(os.path.join(dbg, f"clip{i}_pad.npy"), clips_pad[i][1])
            info.append({"row": i, "clip_path": df.iloc[i]["clip_path"],
                         "onset_sample": int(onset_info[i][0]),
                         "valid_len": int(onset_info[i][1])})
        with open(os.path.join(dbg, "debug_info.json"), "w") as f:
            json.dump(info, f, indent=2)
        log.info(f"dumped {min(3,n)} debug waveforms to {dbg}")

    timing = {}
    for model_name in models:
        if model_name in ("beats_pt", "beats_rand"):
            if model_outputs_exist(args.out_dir, model_name, layers, n):
                log.info(f"{model_name}: all outputs present, skipping (resume)")
                continue
            acc, dt = extract_beats(df, clips_pad, model_name,
                                    random_init=(model_name == "beats_rand"),
                                    layers=layers, batch_size=args.batch_size,
                                    device=device, log=log)
            os.makedirs(os.path.join(args.out_dir, model_name), exist_ok=True)
            for k in layers:
                np.save(os.path.join(args.out_dir, model_name, f"layer{k}.npy"), acc[k])
            timing[model_name] = dt
        elif model_name == "logmel":
            if model_outputs_exist(args.out_dir, "logmel", layers, n):
                log.info("logmel: output present, skipping (resume)")
                continue
            t0 = time.time()
            feats = np.zeros((n, 128), dtype=np.float32)
            for i in tqdm(range(n), desc="logmel", ncols=80):
                feats[i] = logmel_feature(valid_wavs[i])
            assert not np.isnan(feats).any(), "NaN in logmel"
            os.makedirs(os.path.join(args.out_dir, "logmel"), exist_ok=True)
            np.save(os.path.join(args.out_dir, "logmel", "logmel.npy"), feats)
            dt = time.time() - t0
            timing["logmel"] = dt
            log.info(f"logmel: {n} clips in {dt:.1f}s ({1000.0*dt/max(n,1):.1f} ms/clip)")
        else:
            raise ValueError(f"unknown model {model_name}")

    index_path = os.path.join(args.out_dir, "index.csv")
    cols = ["row", "clip_path", "object_id", "material", "domain", "onset_sample", "valid_len"]
    with open(index_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            r = df.iloc[i]
            w.writerow([i, r["clip_path"], r["object_id"], r["material"], r["domain"],
                        int(onset_info[i][0]), int(onset_info[i][1])])
    log.info(f"wrote {index_path} ({n} rows)")

    if timing:
        with open(os.path.join(args.out_dir, "timing.json"), "w") as f:
            json.dump({"n_clips": n, "timing_sec": timing,
                       "per_1000_clips_sec": {k: 1000.0 * v / max(n, 1) for k, v in timing.items()}},
                      f, indent=2)
    log.info("EXTRACT_DONE " + json.dumps({"n": n, "timing": timing}))


if __name__ == "__main__":
    main()
