#!/usr/bin/env python
"""ri_extract_audiomae.py -- RealImpact multi-encoder comparison: AudioMAE features.

AudioMAE (timm port hf_hub:gaunernst/vit_base_patch16_1024_128.audiomae_as2m, AS-2M self-supervised pre-training, not fine-tuned)
on outputs/ri/clips_{raw,norm}.npy ((20400, 32000) float32, 16 kHz, 2 s, row order = data/manifest_realimpact_full.csv);
13 layers x 2 pools, same layout as the BEATs output of src/ri_extract.py: (20400, 13, 2, 768) float16.

Pre-processing (as in the HF README and the official AudioMAE dataset.py):
  kaldi fbank: 128 mel, 25 ms window / 10 ms hop, htk_compat=True, use_energy=False, window_type='hanning', dither=0,
  other torchaudio.compliance.kaldi.fbank defaults (remove_dc_offset=True, preemphasis 0.97, snip_edges=True,
  round_to_power_of_two=True -> 512-point FFT, low_freq=20, high_freq=0 (=Nyquist)).
  A batched GPU implementation (kaldi_fbank_batch) is used; the check stage compares it frame by frame with
  torchaudio.compliance.kaldi.fbank (a1).
  2 s = 32000 samples -> 1 + (32000-400)//160 = 198 frames; zero-padded to 1024 frames in the fbank domain, then
  normalised as (fbank - (-4.2677393)) / (4.5689974 * 2).
tokens: 16x16 patches, grid = 64 time x 8 frequency; timm PatchEmbed = Conv2d -> flatten(2) -> time patch of token k = k // 8
  (time outer; verified with a non-zero localisation test in the check stage, a2). Valid time patches lie fully inside the
  real frames (16p+15 <= 197) -> p = 0..11.
layers: layer 0 = patch_embed + cls + pos_embed (after _pos_embed / patch_drop / norm_pre), layers 1..12 = outputs of the 12 blocks
  (without the final model.norm); the cls token is removed (num_prefix_tokens=1).
pools: pool 0 = mean (valid time patches 0..11 x 8 frequency = 96 tokens); pool 1 = onset (time patches 0..2, 24 tokens, <= 495 ms).

stages:
  check   : a1 (fbank agreement), a2 (token order), hand-written forward vs model.forward_features; written to summary["checks"]
  extract : full extraction of emb_audiomae_{raw,norm}.npy
  verify  : a3 (no inf/nan, std across samples > 0), a4 (same/different object cosine), a5 (row order / clips md5)
Only writes outputs/ri/emb_audiomae_{raw,norm}.npy, outputs/ri/extract_audiomae.log, outputs/ri/extract_audiomae_summary.json
"""
import os, sys, csv, json, time, hashlib, argparse
import numpy as np

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
OUT = os.path.join(ROOT, "outputs/ri")
MANIFEST = os.path.join(ROOT, "data/manifest_realimpact_full.csv")
MD5_REF = os.path.join(ROOT, "plans/.ref_multi_encoder_md5_before.txt")
MODEL_ID = "hf_hub:gaunernst/vit_base_patch16_1024_128.audiomae_as2m"

SR = 16000
N_MELS = 128
TARGET_FRAMES = 1024
NORM_MEAN = -4.2677393
NORM_STD = 4.5689974
PATCH = 16
N_FREQ_PATCH = N_MELS // PATCH
N_TIME_PATCH_ALL = TARGET_FRAMES // PATCH
ONSET_TIME_PATCHES = 3
FBANK_PARAMS = dict(num_mel_bins=128, frame_length=25.0, frame_shift=10.0, htk_compat=True, use_energy=False,
                    window_type="hanning", dither=0.0, sample_frequency=16000.0,
                    remove_dc_offset=True, preemphasis_coefficient=0.97, snip_edges=True,
                    round_to_power_of_two=True, low_freq=20.0, high_freq=0.0, energy_floor=1.0, raw_energy=True)
CHECK_ROWS = [0, 13589, 20399]


def get_logger(logfile):
    import logging
    lg = logging.getLogger("ri_extract_audiomae")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(logfile)):
        h.setFormatter(fmt)
        lg.addHandler(h)
    lg.propagate = False
    return lg


def load_summary(path):
    return json.load(open(path)) if os.path.exists(path) else {"files": {}, "checks": {}}


def save_summary(summary, path):
    tmp = path + ".tmp"
    json.dump(summary, open(tmp, "w"), indent=2)
    os.replace(tmp, path)


class KaldiFbankBatch:
    """Batched re-implementation of torchaudio.compliance.kaldi.fbank with FBANK_PARAMS (use_energy=False)."""

    def __init__(self, device):
        import torch
        from torchaudio.compliance import kaldi
        self.win_len = int(SR * 0.025)
        self.hop = int(SR * 0.010)
        self.n_fft = 512
        self.window = torch.hann_window(self.win_len, periodic=False, dtype=torch.float32).to(device)
        banks, _ = kaldi.get_mel_banks(N_MELS, self.n_fft, float(SR), 20.0, 0.0, 100.0, -500.0, 1.0)
        banks = torch.nn.functional.pad(banks, (0, 1), mode="constant", value=0)
        self.banks = banks.to(device=device, dtype=torch.float32)
        self.eps = torch.finfo(torch.float32).eps

    def __call__(self, x):
        """x: (B, N) float32 tensor on device -> (B, n_frames, 128)"""
        import torch
        fr = x.unfold(-1, self.win_len, self.hop)
        fr = fr - fr.mean(-1, keepdim=True)
        prev = torch.cat([fr[..., :1], fr[..., :-1]], -1)
        fr = fr - 0.97 * prev
        fr = fr * self.window
        fr = torch.nn.functional.pad(fr, (0, self.n_fft - self.win_len))
        spec = torch.fft.rfft(fr).abs().pow(2.0)
        mel = torch.matmul(spec, self.banks.T)
        return torch.clamp(mel, min=self.eps).log()


def fbank_to_input(fb):
    """fb: (B, T, 128) -> normalized, zero-padded (in fbank domain) (B, 1, 1024, 128)"""
    import torch
    B, T, F = fb.shape
    if T < TARGET_FRAMES:
        fb = torch.nn.functional.pad(fb, (0, 0, 0, TARGET_FRAMES - T))
    else:
        fb = fb[:, :TARGET_FRAMES]
    fb = (fb - NORM_MEAN) / (NORM_STD * 2)
    return fb.unsqueeze(1)


def n_valid_time_patches(n_frames):
    return sum(1 for p in range(N_TIME_PATCH_ALL) if PATCH * p + PATCH - 1 <= n_frames - 1)


def load_model(device):
    import timm, torch
    model = timm.create_model(MODEL_ID, pretrained=True)
    model = model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    info = dict(timm=timm.__version__, grid_size=list(model.patch_embed.grid_size),
                img_size=list(model.patch_embed.img_size), in_chans=int(model.patch_embed.proj.in_channels),
                num_prefix_tokens=int(model.num_prefix_tokens), n_blocks=len(model.blocks),
                embed_dim=int(model.embed_dim), global_pool=str(model.global_pool),
                norm_pre=type(model.norm_pre).__name__, patch_embed_flatten=bool(model.patch_embed.flatten),
                n_params=int(sum(p.numel() for p in model.parameters())))
    assert info["grid_size"] == [N_TIME_PATCH_ALL, N_FREQ_PATCH], info
    assert info["num_prefix_tokens"] == 1 and info["n_blocks"] == 12 and info["embed_dim"] == 768, info
    return model, info


def all_layers(model, x):
    """x: (B,1,1024,128) -> list of 13 tensors (B, 512, 768) without cls token."""
    import torch
    with torch.no_grad():
        h = model.patch_embed(x)
        h = model._pos_embed(h)
        h = model.patch_drop(h)
        h = model.norm_pre(h)
        outs = [h]
        for blk in model.blocks:
            h = blk(h)
            outs.append(h)
    npt = model.num_prefix_tokens
    return [o[:, npt:] for o in outs]


def pool_indices(n_valid_tp, device):
    import torch
    tok_time = torch.arange(N_TIME_PATCH_ALL * N_FREQ_PATCH, device=device) // N_FREQ_PATCH
    mean_idx = torch.nonzero(tok_time < n_valid_tp).squeeze(1)
    onset_idx = torch.nonzero(tok_time < ONSET_TIME_PATCHES).squeeze(1)
    return mean_idx, onset_idx


def embed_batch(model, fbank_fn, wav, device):
    """wav (B, 32000) float32 np/torch -> (B, 13, 2, 768) float32 tensor, n_frames, n_valid_tp"""
    import torch
    x = torch.as_tensor(np.ascontiguousarray(wav), dtype=torch.float32, device=device)
    fb = fbank_fn(x)
    n_frames = fb.shape[1]
    nv = n_valid_time_patches(n_frames)
    inp = fbank_to_input(fb)
    outs = all_layers(model, inp)
    mean_idx, onset_idx = pool_indices(nv, device)
    with torch.no_grad():
        P = torch.stack([torch.stack([o[:, mean_idx].mean(1), o[:, onset_idx].mean(1)], 1) for o in outs], 1)
    return P.float(), n_frames, nv, int(mean_idx.numel()), int(onset_idx.numel())


def stage_check(args, log, summary):
    import torch
    from torchaudio.compliance import kaldi
    dev = args.device
    ch = summary.setdefault("checks", {})
    clips = np.load(os.path.join(OUT, "clips_norm.npy"), mmap_mode="r")
    clips_raw = np.load(os.path.join(OUT, "clips_raw.npy"), mmap_mode="r")
    fbank_fn = KaldiFbankBatch(dev)
    fbank_cpu = KaldiFbankBatch("cpu")

    a1 = {}
    for ver, arr in (("norm", clips), ("raw", clips_raw)):
        W = np.asarray(arr[CHECK_ROWS], dtype=np.float32)
        mine = fbank_fn(torch.from_numpy(W).to(dev)).cpu()
        mine_cpu = fbank_cpu(torch.from_numpy(W))
        rows = []
        for i, r in enumerate(CHECK_ROWS):
            w = torch.from_numpy(W[i:i + 1])
            ref = kaldi.fbank(w, htk_compat=True, sample_frequency=SR, use_energy=False, window_type="hanning",
                              num_mel_bins=N_MELS, dither=0.0, frame_shift=10)
            ref_dm = kaldi.fbank(w - w.mean(), htk_compat=True, sample_frequency=SR, use_energy=False,
                                 window_type="hanning", num_mel_bins=N_MELS, dither=0.0, frame_shift=10)
            d = (mine[i] - ref).abs()
            per_frame = d.max(1).values
            rows.append(dict(row=r, n_frames_ref=int(ref.shape[0]), n_frames_mine=int(mine.shape[1]),
                             max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                             max_abs_diff_cpu_impl=float((mine_cpu[i] - ref).abs().max()),
                             argmax_frame_bin=[int(k) for k in np.unravel_index(int(d.argmax()), tuple(d.shape))],
                             ref_value_at_argmax=float(ref.flatten()[int(d.argmax())]),
                             n_frames_maxdiff_gt_1em3=int((per_frame > 1e-3).sum()),
                             max_abs_diff_ref_vs_ref_demeaned=float((ref - ref_dm).abs().max()),
                             ref_min=float(ref.min()), ref_max=float(ref.max()), ref_mean=float(ref.mean())))
            log.info(f"a1 {ver} row {r}: {rows[-1]}")
        a1[ver] = rows
    nf = a1["norm"][0]["n_frames_ref"]
    a1["n_frames"] = nf
    a1["n_valid_time_patches"] = n_valid_time_patches(nf)
    a1["n_valid_tokens_mean_pool"] = n_valid_time_patches(nf) * N_FREQ_PATCH
    a1["n_tokens_onset_pool"] = ONSET_TIME_PATCHES * N_FREQ_PATCH
    a1["max_abs_diff_all"] = max(r["max_abs_diff"] for v in ("norm", "raw") for r in a1[v])
    a1["pass"] = bool(a1["max_abs_diff_all"] < 1e-3 and all(r["n_frames_ref"] == r["n_frames_mine"] for v in ("norm", "raw") for r in a1[v]))
    ch["a1_fbank"] = a1
    log.info(f"a1 summary: n_frames={nf} n_valid_tp={a1['n_valid_time_patches']} max_abs_diff={a1['max_abs_diff_all']:.3e} pass={a1['pass']}")

    model, info = load_model(dev)
    summary["model_info"] = info
    a2 = {}
    with torch.no_grad():
        zero = torch.zeros(1, 1, TARGET_FRAMES, N_MELS, device=dev)
        base = model.patch_embed(zero)
        g = torch.Generator(device="cpu").manual_seed(0)
        tests = {"frames_0_15_all_freq": (slice(0, 16), slice(0, 128)),
                 "frames_16_31_all_freq": (slice(16, 32), slice(0, 128)),
                 "frames_0_15_freq_16_31": (slice(0, 16), slice(16, 32)),
                 "frames_176_191_all_freq": (slice(176, 192), slice(0, 128))}
        for name, (ts, fs) in tests.items():
            x = zero.clone()
            sub = torch.randn(1, 1, ts.stop - ts.start, fs.stop - fs.start, generator=g).to(dev)
            x[:, :, ts, fs] = sub
            d = (model.patch_embed(x) - base).abs().amax(-1)[0]
            nz = torch.nonzero(d > 1e-6).squeeze(1).tolist()
            a2[name] = nz
            log.info(f"a2 {name}: nonzero token idx = {nz}")
        x = zero.clone(); x[:, :, 0:16, :] = 1.0
        l0 = all_layers(model, x)[0] - all_layers(model, zero)[0]
        a2["layer0_path_frames_0_15"] = torch.nonzero(l0.abs().amax(-1)[0] > 1e-6).squeeze(1).tolist()
    exp = {"frames_0_15_all_freq": list(range(0, 8)), "frames_16_31_all_freq": list(range(8, 16)),
           "frames_0_15_freq_16_31": [1], "frames_176_191_all_freq": list(range(88, 96)),
           "layer0_path_frames_0_15": list(range(0, 8))}
    a2["expected_time_outer"] = exp
    a2["pass"] = all(a2[k] == v for k, v in exp.items())
    a2["conclusion"] = "time outer: token k -> time patch k//8, freq patch k%8" if a2["pass"] else "NOT time-outer, fix indexing"
    ch["a2_token_order"] = a2
    log.info(f"a2 pass={a2['pass']}")

    W = torch.from_numpy(np.asarray(clips[CHECK_ROWS], dtype=np.float32)).to(dev)
    inp = fbank_to_input(fbank_fn(W))
    with torch.no_grad():
        ff = model.forward_features(inp)[:, 1:]
        mine = model.norm(all_layers(model, inp)[12])
        ref_inp = []
        for i in range(len(CHECK_ROWS)):
            m = kaldi.fbank(W[i:i + 1].cpu(), htk_compat=True, window_type="hanning", num_mel_bins=128)
            m = torch.nn.functional.pad(m, (0, 0, 0, 1024 - m.shape[0]))
            ref_inp.append(((m - NORM_MEAN) / (NORM_STD * 2)).view(1, 1024, 128))
        ref_inp = torch.stack(ref_inp).to(dev)
        ref_P, _, _, _, _ = embed_batch(model, fbank_fn, clips[CHECK_ROWS], dev)
        outs_ref = all_layers(model, ref_inp)
    fwd = dict(max_abs_diff_forward_features_vs_manual_L12_normed=float((ff - mine).abs().max()),
               max_abs_diff_input_readme_path_vs_batched=float((ref_inp - inp).abs().max()),
               padding_value_after_norm=float(inp[0, 0, -1, 0]),
               max_abs_diff_L12_mean_readme_path_vs_batched=float(
                   (outs_ref[12][:, :96].mean(1) - ref_P[:, 12, 0]).abs().max()),
               check_rows=CHECK_ROWS)
    ch["forward_consistency"] = fwd
    log.info(f"forward consistency: {fwd}")
    save_summary(summary, args.summary)


def stage_extract(args, log, summary):
    import torch
    dev = args.device
    model, info = load_model(dev)
    summary["model_info"] = info
    fbank_fn = KaldiFbankBatch(dev)
    for v in args.versions.split(","):
        fn = f"emb_audiomae_{v}.npy"
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            log.info(f"{fn} exists, skip")
            continue
        clips = np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r")
        n = clips.shape[0]
        out = np.zeros((n, 13, 2, 768), dtype=np.float16)
        st = dict(max_abs_fp32=0.0, n_inf_fp32=0, n_nan_fp32=0)
        t0 = time.time()
        meta = None
        for s in range(0, n, args.batch_size):
            e = min(s + args.batch_size, n)
            P, nf, nv, nmean, nons = embed_batch(model, fbank_fn, clips[s:e], dev)
            if meta is None:
                meta = dict(n_frames=nf, n_valid_time_patches=nv, n_tokens_mean=nmean, n_tokens_onset=nons)
                log.info(f"{fn}: {meta}")
            assert (nf, nv) == (meta["n_frames"], meta["n_valid_time_patches"])
            st["max_abs_fp32"] = max(st["max_abs_fp32"], float(P.abs().max()))
            st["n_inf_fp32"] += int(torch.isinf(P).sum())
            st["n_nan_fp32"] += int(torch.isnan(P).sum())
            out[s:e] = P.cpu().numpy().astype(np.float16)
            if (s // args.batch_size) % 20 == 0:
                log.info(f"{fn}: {e}/{n} ({time.time() - t0:.1f}s)")
        dt = time.time() - t0
        np.save(p + ".partial.npy", out)
        os.replace(p + ".partial.npy", p)
        summary["files"][fn] = dict(shape=list(out.shape), dtype=str(out.dtype), seconds=round(dt, 1),
                                    nan_count=int(np.isnan(out).sum()), inf_count=int(np.isinf(out).sum()),
                                    max_abs_fp32_before_cast=st["max_abs_fp32"],
                                    nan_fp32=st["n_nan_fp32"], inf_fp32=st["n_inf_fp32"], **meta)
        log.info(f"{fn}: {summary['files'][fn]}")
        save_summary(summary, args.summary)


def md5_file(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stage_verify(args, log, summary):
    ch = summary.setdefault("checks", {})
    rows = list(csv.DictReader(open(MANIFEST)))
    names = np.array([r["name"] for r in rows])
    clip_ids = [r["clip_id"] for r in rows]

    a3 = {}
    for v in args.versions.split(","):
        E = np.load(os.path.join(OUT, f"emb_audiomae_{v}.npy"), mmap_mode="r")
        d = dict(shape=list(E.shape), dtype=str(E.dtype), n_nan=0, n_inf=0, per_layer={})
        for L in range(13):
            X = np.asarray(E[:, L], dtype=np.float32)
            d["n_nan"] += int(np.isnan(X).sum())
            d["n_inf"] += int(np.isinf(X).sum())
            sd = X.std(0)
            d["per_layer"][L] = dict(mean_std_meanpool=float(sd[0].mean()), mean_std_onset=float(sd[1].mean()),
                                     min_std_meanpool=float(sd[0].min()), min_std_onset=float(sd[1].min()),
                                     n_dims_std0=int((sd == 0).sum()))
        d["pass"] = bool(d["n_nan"] == 0 and d["n_inf"] == 0 and d["shape"] == [20400, 13, 2, 768]
                         and d["dtype"] == "float16"
                         and all(x["mean_std_meanpool"] > 0 and x["mean_std_onset"] > 0 for x in d["per_layer"].values()))
        a3[v] = d
        log.info(f"a3 {v}: nan={d['n_nan']} inf={d['n_inf']} pass={d['pass']} "
                 f"std L0/L12 mean-pool={d['per_layer'][0]['mean_std_meanpool']:.4f}/{d['per_layer'][12]['mean_std_meanpool']:.4f}")
    ch["a3_nan_const"] = a3

    rng = np.random.default_rng(0)
    N = len(rows)
    same, diff = [], []
    while len(same) < 200:
        i, j = rng.integers(0, N, 2)
        if i != j and names[i] == names[j]:
            same.append((int(i), int(j)))
    while len(diff) < 200:
        i, j = rng.integers(0, N, 2)
        if names[i] != names[j]:
            diff.append((int(i), int(j)))
    a4 = dict(seed=0, n_same=200, n_diff=200, layer=12, pool="mean")
    for v in args.versions.split(","):
        E = np.load(os.path.join(OUT, f"emb_audiomae_{v}.npy"), mmap_mode="r")

        def cos(pairs):
            a = np.stack([np.asarray(E[i, 12, 0], dtype=np.float32) for i, _ in pairs])
            b = np.stack([np.asarray(E[j, 12, 0], dtype=np.float32) for _, j in pairs])
            return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        cs, cd = cos(same), cos(diff)
        a4[v] = dict(same_mean=float(cs.mean()), same_std=float(cs.std()), diff_mean=float(cd.mean()),
                     diff_std=float(cd.std()), pass_=bool(cs.mean() > cd.mean()))
        log.info(f"a4 {v}: {a4[v]}")
    a4["pass"] = all(a4[v]["pass_"] for v in args.versions.split(","))
    ch["a4_same_vs_diff_cos"] = a4

    ref = {}
    for line in open(MD5_REF):
        h, pth = line.split()
        ref[pth] = h
    meta = json.load(open(os.path.join(OUT, "clips_meta.json")))
    a5 = dict(manifest_rows=N, md5={})
    for v in ("raw", "norm"):
        k = f"outputs/ri/clips_{v}.npy"
        m = md5_file(os.path.join(ROOT, k))
        a5["md5"][k] = dict(now=m, ref=ref.get(k), match=bool(m == ref.get(k)))
    raw = np.load(os.path.join(OUT, "clips_raw.npy"), mmap_mode="r")
    peaks = np.abs(np.asarray(raw)).max(1)
    a5["clips_rows"] = int(raw.shape[0])
    a5["emb_rows"] = {v: int(np.load(os.path.join(OUT, f"emb_audiomae_{v}.npy"), mmap_mode="r").shape[0])
                      for v in args.versions.split(",")}
    a5["argmax_peak_row_now"] = int(peaks.argmax())
    a5["meta_max_peak_row"] = int(meta["max_peak_row"])
    a5["meta_max_peak_clip_id"] = meta["max_peak_clip_id"]
    a5["manifest_clip_id_at_meta_row"] = clip_ids[meta["max_peak_row"]]
    a5["peak_at_meta_row"] = float(peaks[meta["max_peak_row"]])
    a5["meta_raw_max_peak"] = float(meta["raw_max_peak"])
    a5["pass"] = bool(all(x["match"] for x in a5["md5"].values()) and a5["clips_rows"] == N
                      and all(n == N for n in a5["emb_rows"].values())
                      and a5["argmax_peak_row_now"] == a5["meta_max_peak_row"]
                      and a5["manifest_clip_id_at_meta_row"] == a5["meta_max_peak_clip_id"]
                      and abs(a5["peak_at_meta_row"] - a5["meta_raw_max_peak"]) < 1e-7)
    ch["a5_row_order"] = a5
    log.info(f"a5: {a5}")
    save_summary(summary, args.summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["check", "extract", "verify", "all"], default="all")
    ap.add_argument("--versions", default="raw,norm")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    args.summary = os.path.join(OUT, "extract_audiomae_summary.json")
    import torch
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log = get_logger(os.path.join(OUT, "extract_audiomae.log"))
    summary = load_summary(args.summary)
    import torchaudio, timm
    summary.update(dict(
        model=MODEL_ID, pretraining="AudioMAE ViT-B/16, AudioSet-2M self-supervised MAE, not fine-tuned",
        fbank_params=FBANK_PARAMS, fbank_impl="batched GPU re-implementation of torchaudio.compliance.kaldi.fbank (checked in a1)",
        waveform_scale="clips as stored ([-1,1] float, peak <= 0.95); no x32768 scaling (AudioMAE/README use torchaudio.load floats)",
        norm=dict(mean=NORM_MEAN, std=NORM_STD, formula="(fbank - mean) / (std * 2)", source="HF README == AudioMAE official"),
        padding=f"fbank zero-padded to {TARGET_FRAMES} frames before normalization (HF README / official dataset.py)",
        emb_layout="(N, 13 layers [0=patch_embed+cls+pos (after _pos_embed/norm_pre), 1..12=block outputs, no final norm], "
                   "2 pools [0=mean over valid tokens = time patches 0-11 x 8 freq = 96, 1=onset = time patches 0-2 x 8 = 24 tokens, <=0.495 s], 768) float16; cls removed",
        batch_size=args.batch_size, device=args.device, torch=torch.__version__, torchaudio=torchaudio.__version__,
        timm=timm.__version__, tf32=False,
        cuda_device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    t0 = time.time()
    if args.stage in ("check", "all"):
        stage_check(args, log, summary)
    if args.stage in ("extract", "all"):
        stage_extract(args, log, summary)
    if args.stage in ("verify", "all"):
        stage_verify(args, log, summary)
    summary.setdefault("stage_seconds", {})[args.stage] = round(time.time() - t0, 1)
    save_summary(summary, args.summary)
    log.info(f"RI_EXTRACT_AUDIOMAE_DONE stage={args.stage}")


if __name__ == "__main__":
    main()
