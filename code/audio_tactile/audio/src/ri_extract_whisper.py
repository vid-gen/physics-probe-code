#!/usr/bin/env python
"""ri_extract_whisper.py -- RealImpact multi-encoder comparison: Whisper-large-v3 encoder features.

Input outputs/ri/clips_{raw,norm}.npy ((20400, 32000) float32, 16 kHz, 2 s, row order = data/manifest_realimpact_full.csv)
Model: openai/whisper-large-v3, transformers WhisperModel(...).encoder, fp32 (checkpoint stored as fp16, upcast at load time),
      eval, TF32 off, attn_implementation = transformers default (recorded in the summary).
Front end: default WhisperFeatureExtractor (128 mel, n_fft 400, hop 160, waveform zero-padded to 30 s = 480000 samples,
      log10 mel power, floor at max-8 per clip (80 dB range), then (x+4)/4). Input (B, 128, 3000).
Encoder: conv1(k3,s1) -> gelu -> conv2(k3,s2) -> gelu -> + positional embedding -> 32 layers; 1500 tokens (50 Hz, 20 ms per token);
      no attention mask (official usage); the padded silence of the 30 s window takes part in attention.
Layers (real index): 0 = after conv+pos (= hidden_states[0] = input of layers[0]); k = 1..32 = output of encoder layer k (layers[k-1]).
      Note: hidden_states[32] of transformers already passed the final encoder.layer_norm; here real layer 32 is taken
      before that layer norm (forward hook on layers[31]); see summary["deviations"].
      Stored index i <-> real layer 4i (i = 0..8), see outputs/ri/emb_whisper_layer_map.json.
Pools: pool 0 = mean (valid tokens 0..99 = first 2 s); pool 1 = onset (tokens 0..24 = first 0.5 s).
Outputs: outputs/ri/emb_whisper_{raw,norm}.npy (20400, 9, 2, 1280) float16; outputs/ri/emb_whisper_layer_map.json;
      outputs/ri/extract_whisper.log; outputs/ri/extract_whisper_summary.json
Stages:
  --stage checks   d1 (front-end parameters, padding, max, raw/norm input difference), d2 (token time alignment),
                   d7 (2-s truncated positional embedding vs 30-s padding), layer semantics (hook vs hidden_states;
                   L32 pre-LN vs post-LN), GPU vs CPU agreement
  --stage extract  full extraction (existing files are not overwritten)
  --stage verify   d3 (inf/nan, not constant), d4 (same/different object cosine), d5 (row order / clips md5),
                   d6 (independent hand-written forward of L32 on 5 rows)
"""
import os, sys, json, time, argparse, hashlib
import numpy as np

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
OUT = os.path.join(ROOT, "outputs/ri")
MAN = os.path.join(ROOT, "data/manifest_realimpact_full.csv")
MD5_REF = os.path.join(ROOT, "plans/.ref_multi_encoder_md5_before.txt")
MODEL_ID = "openai/whisper-large-v3"
SR = 16000
N_VALID_TOK = 100
N_ONSET_TOK = 25
REAL_LAYERS = list(range(0, 33, 4))
N_STORE = len(REAL_LAYERS)
D = 1280
CHECK_ROWS = [0, 10200, 20399]
SUMM = os.path.join(OUT, "extract_whisper_summary.json")
LAYER_MAP = os.path.join(OUT, "emb_whisper_layer_map.json")


def get_logger():
    import logging
    lg = logging.getLogger("ri_extract_whisper")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(OUT, "extract_whisper.log"))):
        h.setFormatter(fmt); lg.addHandler(h)
    lg.propagate = False
    return lg


def load_summary():
    return json.load(open(SUMM)) if os.path.exists(SUMM) else {"files": {}}


def save_summary(s):
    json.dump(s, open(SUMM, "w"), indent=2)


def setup_torch():
    import torch
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def load_fe():
    from transformers import WhisperFeatureExtractor
    return WhisperFeatureExtractor.from_pretrained(MODEL_ID)


def load_encoder(device):
    import torch
    from transformers import WhisperModel
    m = WhisperModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    enc = m.encoder
    del m.decoder
    enc = enc.to(device).eval()
    return enc


def fe_batch(fe, X):
    """X: (B, 32000) float32 -> torch (B, 128, 3000) float32, default WhisperFeatureExtractor call (padded to 30 s)."""
    out = fe([np.asarray(x, dtype=np.float32) for x in X], sampling_rate=SR, return_tensors="pt")
    return out["input_features"]


class Pooler:
    """Hooks on the official encoder.forward: real layer 0 = input of layers[0] (pre-hook), real layer k>=1 = output of layers[k-1].
    Every layer is pooled immediately over tokens 0..99 (mean) and 0..24 (onset), giving (B, 9, 2, 1280)."""

    def __init__(self, enc):
        self.enc = enc
        self.buf = {}
        self.handles = []
        self.handles.append(enc.layers[0].register_forward_pre_hook(self._pre0))
        for k in REAL_LAYERS[1:]:
            self.handles.append(enc.layers[k - 1].register_forward_hook(self._mk(k)))

    @staticmethod
    def _pool(h):
        import torch
        return torch.stack([h[:, :N_VALID_TOK].mean(1), h[:, :N_ONSET_TOK].mean(1)], 1)

    def _pre0(self, mod, args):
        self.buf[0] = self._pool(args[0])

    def _mk(self, k):
        def f(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            self.buf[k] = self._pool(h)
        return f

    def __call__(self, x):
        import torch
        self.buf = {}
        with torch.no_grad():
            self.enc(x)
        return torch.stack([self.buf[k] for k in REAL_LAYERS], 1)

    def remove(self):
        for h in self.handles:
            h.remove()


def manual_forward(enc, x, n_pos=None):
    """Independent hand-written forward (no encoder.forward, no hooks): returns the full token sequences of the 33 real layers [0..32]
    (L32 = before layer_norm). n_pos: positional embedding / input truncated to the first n_pos tokens (used by d7); None = official 1500."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        h = F.gelu(enc.conv1(x))
        h = F.gelu(enc.conv2(h)).permute(0, 2, 1)
        T = h.shape[1]
        h = h + enc.embed_positions.weight[:T]
        outs = [h]
        for layer in enc.layers:
            o = layer(h, None, layer_head_mask=None)
            h = o[0] if isinstance(o, tuple) else o
            outs.append(h)
    return outs


def stage_checks(args, log):
    torch = setup_torch()
    import pandas as pd
    import transformers
    summ = load_summary()
    fe = load_fe()
    M = pd.read_csv(MAN)
    clips = {v: np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    rows = CHECK_ROWS
    fe_cfg = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(type(v))) for k, v in fe.to_dict().items()
              if k != "mel_filters"}
    d1 = dict(fe_config=fe_cfg, mel_filters_shape=list(np.asarray(fe.mel_filters).shape), rows=rows,
              clip_ids=[M.clip_id[r] for r in rows], per_clip=[], raw_minus_norm=[])
    IF = {}
    for v in ("raw", "norm"):
        X = np.stack([np.asarray(clips[v][r]) for r in rows])
        iv = fe_batch(fe, X)
        IF[v] = iv
        Xp = np.zeros((len(rows), fe.n_samples), np.float32); Xp[:, :X.shape[1]] = X
        ref_np = fe._np_extract_fbank_features(Xp, "cpu")
        for i, r in enumerate(rows):
            a = iv[i].numpy()
            real, pad = a[:, :200], a[:, 201:]
            d = dict(version=v, row=r, shape=list(a.shape), max=float(a.max()), min=float(a.min()),
                     floor_expected_from_max=float(a.max() - 2.0),
                     pad_region_unique=sorted(set(np.round(pad.ravel(), 6).tolist()))[:5],
                     pad_region_n_unique=int(len(set(np.round(pad.ravel(), 6).tolist()))),
                     real_mean=float(real.mean()), real_std=float(real.std()),
                     frac_real_at_floor=float((np.abs(real - a.min()) < 1e-6).mean()),
                     frame200_mean=float(a[:, 200].mean()),
                     log10_max_power=float(a.max() * 4 - 4),
                     clamp_1e10_floor_active=bool(a.min() > a.max() - 2.0 + 1e-6),
                     maxabs_vs_numpy_path=float(np.abs(ref_np[i] - a).max()),
                     waveform_peak=float(np.abs(X[i]).max()))
            d1["per_clip"].append(d)
    for i, r in enumerate(rows):
        g = float(np.abs(np.asarray(clips["raw"][r])).max() / np.abs(np.asarray(clips["norm"][r])).max())
        diff = (IF["raw"][i] - IF["norm"][i]).numpy()
        dr = diff[:, :200]
        d1["raw_minus_norm"].append(dict(
            row=r, amp_ratio_raw_over_norm=g, expected_const_offset=float(np.log10(g) / 2.0),
            real_region_mean=float(dr.mean()), real_region_std=float(dr.std()),
            real_region_min=float(dr.min()), real_region_max=float(dr.max()),
            pad_region_mean=float(diff[:, 201:].mean()),
            maxabs_real_region=float(np.abs(dr).max()),
            frac_real_within_1e4_of_expected=float((np.abs(dr - np.log10(g) / 2.0) < 1e-4).mean())))
    log.info("d1 fe_config: " + json.dumps(fe_cfg))
    for d in d1["per_clip"]:
        log.info(f"d1 clip: {d}")
    for d in d1["raw_minus_norm"]:
        log.info(f"d1 raw-norm: {d}")
    summ["d1"] = d1
    enc = load_encoder(args.device)
    summ.update(dict(model_id=MODEL_ID, transformers=transformers.__version__, torch=torch.__version__,
                     attn_implementation=getattr(enc.config, "_attn_implementation", None),
                     encoder_n_params=int(sum(p.numel() for p in enc.parameters())),
                     cudnn_version=torch.backends.cudnn.version()))
    x = IF["norm"][1:2].to(args.device)
    with torch.no_grad():
        o = enc(x, output_hidden_states=True)
    hs = o.hidden_states
    man = manual_forward(enc, x)
    pooler = Pooler(enc)
    P = pooler(x)[0].float().cpu()
    pooler.remove()
    lc = dict(n_hidden_states=len(hs), hidden_state_tokens=int(hs[0].shape[1]))
    lc["max_abs_hs_vs_manual_k0_31"] = float(max((hs[k] - man[k]).abs().max() for k in range(32)))
    lc["max_abs_hs32_vs_layernorm_manual32"] = float((hs[32] - enc.layer_norm(man[32])).abs().max())
    lc["max_abs_hs32_vs_manual32_preLN"] = float((hs[32] - man[32]).abs().max())
    lc["max_abs_last_hidden_vs_hs32"] = float((o.last_hidden_state - hs[32]).abs().max())
    ref = torch.stack([torch.stack([man[k][0, :N_VALID_TOK].mean(0), man[k][0, :N_ONSET_TOK].mean(0)], 0) for k in REAL_LAYERS], 0).cpu()
    lc["max_rel_pooler_vs_manual"] = float(((P - ref).norm(dim=-1) / ref.norm(dim=-1)).max())
    pre, post = man[32][0, :N_VALID_TOK].mean(0), hs[32][0, :N_VALID_TOK].mean(0)
    lc["L32_mean_cos_preLN_vs_postLN"] = float(torch.nn.functional.cosine_similarity(pre, post, dim=0))
    lc["L32_preLN_token_maxabs"] = float(man[32][0].abs().max()); lc["L32_postLN_token_maxabs"] = float(hs[32][0].abs().max())
    lc["per_layer_token_maxabs"] = {str(k): float(man[k][0].abs().max()) for k in REAL_LAYERS}
    log.info(f"layer_semantics: {lc}")
    summ["layer_semantics"] = lc
    enc_cpu = load_encoder("cpu")
    pc = Pooler(enc_cpu)
    Pc = pc(IF["norm"][1:2])[0].float()
    pc.remove(); del enc_cpu
    rel = ((P - Pc).norm(dim=-1) / Pc.norm(dim=-1))
    summ["gpu_vs_cpu"] = dict(row=rows[1], max_rel_err_over_layers_pools=float(rel.max()),
                              per_layer_max=[float(v) for v in rel.max(1).values])
    log.info(f"gpu_vs_cpu: {summ['gpu_vs_cpu']}")
    d2 = {}
    base = torch.zeros(1, 128, 3000, device=args.device)

    def changed_tokens(xx, bb):
        with torch.no_grad():
            h1 = manual_forward_l0(enc, xx); h0 = manual_forward_l0(enc, bb)
            hsx = enc(xx, output_hidden_states=True).hidden_states[0]
            hsb = enc(bb, output_hidden_states=True).hidden_states[0]
        dd = (hsx - hsb).abs().sum(-1)[0]
        assert float((h1 - hsx).abs().max()) < 1e-4 and float((h0 - hsb).abs().max()) < 1e-4
        return torch.nonzero(dd > 1e-6).flatten().cpu().tolist()

    probes = {"mel_frames_0_31(0.32s)": (0, 32), "mel_frames_0_1": (0, 2), "mel_frames_100_101": (100, 102),
              "mel_frames_198_199": (198, 200), "mel_frames_2998_2999": (2998, 3000)}
    for k, (a, b) in probes.items():
        xx = base.clone(); xx[0, :, a:b] = 1.0
        idx = changed_tokens(xx, base)
        d2[k] = dict(frames=[a, b - 1], nonzero_token_idx=idx,
                     expected_idx=list(range(max(0, -((2 - a) // 2)), min(1499, (b + 1) // 2) + 1)))
    rng = np.random.default_rng(0)
    w = np.zeros((1, 32000), np.float32); w[0, :5120] = rng.standard_normal(5120).astype(np.float32) * 0.1
    ivw = fe_batch(fe, w)
    floor = float(ivw.min())
    nz_frames = torch.nonzero((ivw[0] != floor).any(0)).flatten().tolist()
    basew = torch.full_like(ivw, floor)
    idx = changed_tokens(ivw.to(args.device), basew.to(args.device))
    d2["waveform_first_0.32s_noise"] = dict(n_samples_nonzero=5120, floor_value=floor,
                                            input_frames_above_floor=[min(nz_frames), max(nz_frames)],
                                            nonzero_token_idx_range=[min(idx), max(idx)], n_nonzero_tokens=len(idx),
                                            nonzero_token_idx=idx)
    d2["token_rate_hz"] = 50.0
    d2["conv_receptive_field"] = "token j <- conv2 taps 2j-1..2j+1 <- conv1 taps -> mel frames 2j-2..2j+2 (frame t centred at 10t ms)"
    for k, v in d2.items():
        log.info(f"d2 {k}: {v}")
    summ["d2"] = d2
    d7 = dict(rows=rows, per_clip=[])
    for v in ("raw", "norm"):
        for i, r in enumerate(rows):
            x30 = IF[v][i:i + 1].to(args.device)
            full = manual_forward(enc, x30)
            outA = manual_forward(enc, x30[:, :, :200])
            ivB = fe(np.asarray(clips[v][r:r + 1]), sampling_rate=SR, return_tensors="pt", padding="max_length",
                     max_length=32000)["input_features"]
            outB = manual_forward(enc, ivB.to(args.device))
            rec = dict(version=v, row=r, frames_B=int(ivB.shape[-1]),
                       input_B_vs_30s_first200_maxabs=float((ivB[0] - IF[v][i, :, :200]).abs().max()),
                       input_B_vs_30s_first200_maxabs_excl_last2=float((ivB[0, :, :198] - IF[v][i, :, :198]).abs().max()))
            for tag, oo in (("A_slice200", outA), ("B_fe2s", outB)):
                for k in REAL_LAYERS:
                    for pn, nt in (("mean", N_VALID_TOK), ("onset", N_ONSET_TOK)):
                        c = torch.nn.functional.cosine_similarity(oo[k][0, :nt].mean(0), full[k][0, :nt].mean(0), dim=0)
                        rec[f"{tag}_L{k}_{pn}_cos"] = float(c)
            d7["per_clip"].append(rec)
            log.info(f"d7: {v} row {r}: A L32 mean cos={rec['A_slice200_L32_mean_cos']:.4f}, "
                     f"B L32 mean cos={rec['B_fe2s_L32_mean_cos']:.4f}, A L0={rec['A_slice200_L0_mean_cos']:.4f}, "
                     f"A L16={rec['A_slice200_L16_mean_cos']:.4f}")
    d7["min_A_L32_mean_cos"] = float(min(d["A_slice200_L32_mean_cos"] for d in d7["per_clip"]))
    d7["min_B_L32_mean_cos"] = float(min(d["B_fe2s_L32_mean_cos"] for d in d7["per_clip"]))
    summ["d7"] = d7
    save_summary(summ)
    log.info("CHECKS_DONE")


def manual_forward_l0(enc, x):
    import torch.nn.functional as F
    h = F.gelu(enc.conv1(x))
    h = F.gelu(enc.conv2(h)).permute(0, 2, 1)
    return h + enc.embed_positions.weight[:h.shape[1]]


def stage_extract(args, log):
    torch = setup_torch()
    import transformers
    summ = load_summary()
    fe = load_fe()
    enc = load_encoder(args.device)
    pooler = Pooler(enc)
    layer_map = {str(i): k for i, k in enumerate(REAL_LAYERS)}
    if args.limit is None:
        json.dump(layer_map, open(LAYER_MAP, "w"), indent=1)
    summ.update(dict(model_id=MODEL_ID, transformers=transformers.__version__, torch=torch.__version__,
                     batch_size=args.batch_size, device=args.device,
                     cuda_device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     precision="fp32 (TF32 disabled); checkpoint weights stored fp16 (model.safetensors), upcast to fp32",
                     attn_implementation=getattr(enc.config, "_attn_implementation", None),
                     layer_map=layer_map,
                     fe_params=dict(feature_size=fe.feature_size, n_fft=fe.n_fft, hop_length=fe.hop_length,
                                    n_samples=fe.n_samples, nb_max_frames=fe.nb_max_frames, sampling_rate=fe.sampling_rate,
                                    padding_value=fe.padding_value, dither=getattr(fe, "dither", None),
                                    log="log10(clamp(mel_power, 1e-10))", floor="max(x, clip_max - 8)", scale="(x + 4) / 4"),
                     emb_layout=("whisper: (N, 9 stored layers [i <-> real layer 4i; real 0 = conv+pos (hidden_states[0]); "
                                 "real k>=1 = output of encoder layer k (layers[k-1]); real 32 is BEFORE final encoder.layer_norm], "
                                 "2 pools [0=mean over tokens 0..99 (0-2 s), 1=onset tokens 0..24 (0-0.5 s)], 1280) float16; "
                                 "input = 2 s clip zero-padded to 30 s (official), no attention mask")))
    if args.limit is None:
        save_summary(summ)
    for v in args.versions.split(","):
        fn = f"emb_whisper_{v}.npy"
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            log.info(f"{fn} exists, skip"); continue
        clips = np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r")
        n = clips.shape[0] if args.limit is None else args.limit
        out = np.zeros((n, N_STORE, 2, D), dtype=np.float16)
        st = dict(max_abs_fp32=0.0, n_inf_fp32=0, n_nan_fp32=0)
        log.info(f"start {fn} (n={n})")
        t0 = time.time(); tfe = 0.0
        for s in range(0, n, args.batch_size):
            e = min(s + args.batch_size, n)
            t1 = time.time()
            iv = fe_batch(fe, np.asarray(clips[s:e]))
            tfe += time.time() - t1
            P = pooler(iv.to(args.device)).float()
            st["max_abs_fp32"] = max(st["max_abs_fp32"], float(P.abs().max()))
            st["n_inf_fp32"] += int(torch.isinf(P).sum()); st["n_nan_fp32"] += int(torch.isnan(P).sum())
            out[s:e] = P.cpu().numpy().astype(np.float16)
            if (s // args.batch_size) % 20 == 0:
                el = time.time() - t0
                log.info(f"{fn}: {e}/{n} ({el:.1f}s, fe {tfe:.1f}s, eta {el / e * (n - e):.0f}s)")
        dt = time.time() - t0
        if args.limit is not None:
            p = os.path.join(args.tmp_dir, f"_tmp_whisper_{v}_limit{n}.npy")
            np.save(p, out)
            log.info(f"[limit] {p}: {dt:.1f}s, max_abs {st['max_abs_fp32']:.2f}, nan {st['n_nan_fp32']}, inf {st['n_inf_fp32']}")
            continue
        np.save(p, out)
        summ["files"][os.path.basename(p)] = dict(
            shape=list(out.shape), dtype=str(out.dtype), seconds=round(dt, 1), fe_seconds=round(tfe, 1),
            nan_count=int(np.isnan(out).sum()), inf_count=int(np.isinf(out).sum()),
            max_abs_fp32_before_cast=st["max_abs_fp32"], nan_fp32=st["n_nan_fp32"], inf_fp32=st["n_inf_fp32"])
        log.info(f"{fn}: {summ['files'][os.path.basename(p)]}")
        save_summary(summ)
    pooler.remove()
    log.info("RI_EXTRACT_WHISPER_DONE")


def md5_file(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stage_verify(args, log):
    torch = setup_torch()
    import pandas as pd
    summ = load_summary()
    M = pd.read_csv(MAN)
    E = {v: np.load(os.path.join(OUT, f"emb_whisper_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    d3 = {}
    for v, A in E.items():
        a = np.asarray(A)
        per = {}
        for i in range(N_STORE):
            for pl in range(2):
                x = a[:, i, pl, :].astype(np.float32)
                sd = x.std(0)
                ma = np.abs(x).mean(0)
                top = np.argsort(-ma)[:3]
                per[f"L{REAL_LAYERS[i]}_p{pl}"] = dict(mean_std=float(sd.mean()), min_std=float(sd.min()),
                                                       n_dims_std0=int((sd == 0).sum()),
                                                       top3_dims_by_mean_abs=[int(t) for t in top],
                                                       top3_mean_abs=[float(ma[t]) for t in top],
                                                       median_dim_mean_abs=float(np.median(ma)))
        d3[v] = dict(shape=list(a.shape), dtype=str(a.dtype), n_nan=int(np.isnan(a).sum()), n_inf=int(np.isinf(a).sum()),
                     max_abs=float(np.abs(a.astype(np.float32)).max()),
                     n_rows_all_zero=int((np.abs(a).reshape(len(a), -1).max(1) == 0).sum()),
                     min_over_layerpool_of_mean_std=float(min(d["mean_std"] for d in per.values())),
                     total_dims_std0=int(sum(d["n_dims_std0"] for d in per.values())),
                     per_layer_pool=per)
        del a
    log.info("d3: " + json.dumps({v: {k: x for k, x in d.items() if k != "per_layer_pool"} for v, d in d3.items()}))
    summ["d3"] = d3
    rng = np.random.default_rng(0)
    obj = M["name"].values
    by = {o: np.where(obj == o)[0] for o in np.unique(obj)}
    objs = list(by)
    same, diff = [], []
    while len(same) < 200:
        o = objs[rng.integers(len(objs))]
        i, j = rng.choice(by[o], 2, replace=False)
        same.append((int(i), int(j)))
    while len(diff) < 200:
        i, j = rng.integers(len(M), size=2)
        if obj[i] != obj[j]:
            diff.append((int(i), int(j)))

    def cos(A, pairs, L, pl=0):
        x = np.stack([A[i, L, pl].astype(np.float32) for i, _ in pairs])
        y = np.stack([A[j, L, pl].astype(np.float32) for _, j in pairs])
        return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))

    d4 = dict(seed=0, n_same=200, n_diff=200, stored_layer=8, real_layer=32, pool="mean")
    for v, A in E.items():
        cs, cd = cos(A, same, 8), cos(A, diff, 8)
        d4[v] = dict(same_mean=float(cs.mean()), diff_mean=float(cd.mean()), same_std=float(cs.std()), diff_std=float(cd.std()),
                     gap=float(cs.mean() - cd.mean()), pass_=bool(cs.mean() > cd.mean()),
                     per_layer_gap={str(REAL_LAYERS[i]): float(cos(A, same, i).mean() - cos(A, diff, i).mean()) for i in range(N_STORE)})
        pb = os.path.join(OUT, f"emb_beats_{v}.npy")
        if os.path.exists(pb):
            B = np.load(pb, mmap_mode="r")
            bs_, bd_ = cos(B, same, 12), cos(B, diff, 12)
            d4[v]["reference_beats_L12_same_mean"] = float(bs_.mean()); d4[v]["reference_beats_L12_diff_mean"] = float(bd_.mean())
    log.info("d4: " + json.dumps(d4))
    summ["d4"] = d4
    ref = {}
    for line in open(MD5_REF):
        h, f = line.split()
        ref[f] = h
    clips_md5 = {v: md5_file(os.path.join(OUT, f"clips_{v}.npy")) for v in ("raw", "norm")}
    meta = json.load(open(os.path.join(OUT, "clips_meta.json")))
    raw = np.load(os.path.join(OUT, "clips_raw.npy"), mmap_mode="r")
    peaks = np.empty(len(M), np.float32)
    for s in range(0, len(M), 2000):
        peaks[s:s + 2000] = np.abs(np.asarray(raw[s:s + 2000])).max(1)
    d5 = dict(clips_md5=clips_md5,
              ref_md5={v: ref.get(f"outputs/ri/clips_{v}.npy") for v in ("raw", "norm")},
              md5_match={v: clips_md5[v] == ref.get(f"outputs/ri/clips_{v}.npy") for v in ("raw", "norm")},
              n_rows=dict(manifest=int(len(M)), clips=int(raw.shape[0]), emb_raw=int(E["raw"].shape[0]), emb_norm=int(E["norm"].shape[0])),
              raw_peak_argmax=int(peaks.argmax()), clips_meta_max_peak_row=int(meta["max_peak_row"]),
              raw_peak_argmax_clip_id=str(M.clip_id[int(peaks.argmax())]), clips_meta_max_peak_clip_id=meta["max_peak_clip_id"],
              manifest_md5=md5_file(MAN),
              emb_md5={v: md5_file(os.path.join(OUT, f"emb_whisper_{v}.npy")) for v in ("raw", "norm")})
    d5["pass_"] = bool(all(d5["md5_match"].values()) and d5["raw_peak_argmax"] == d5["clips_meta_max_peak_row"]
                       and len(set(d5["n_rows"].values())) == 1)
    log.info("d5: " + json.dumps(d5))
    summ["d5"] = d5
    fe = load_fe()
    enc = load_encoder(args.device)
    rng6 = np.random.default_rng(1)
    rows6 = sorted(rng6.choice(len(M), 5, replace=False).tolist())
    clips = {v: np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    recs = []
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    for v in ("raw", "norm"):
        for r in rows6:
            iv = fe(np.asarray(clips[v][r], dtype=np.float32), sampling_rate=SR, return_tensors="pt")["input_features"]
            allh = manual_forward(enc, iv.to(args.device))
            h = allh[32][0].float().cpu().numpy()
            if r == rows6[0]:
                ma = {}
                for k in REAL_LAYERS:
                    hk = allh[k][0].abs()
                    tok_max = hk.max(1).values
                    t_arg = int(tok_max.argmax()); d_arg = int(hk[t_arg].argmax())
                    ma[str(k)] = dict(token_argmax=t_arg, dim_argmax=d_arg, maxabs=float(tok_max.max()),
                                      maxabs_tokens_0_99=float(tok_max[:N_VALID_TOK].max()),
                                      n_tokens_maxabs_gt_100=int((tok_max > 100).sum()),
                                      tokens_maxabs_gt_100=torch.nonzero(tok_max > 100).flatten().cpu().tolist()[:20])
                summ.setdefault("massive_activation", {})[f"{v}_row{r}"] = ma
                log.info(f"massive_activation {v} row {r}: {ma}")
            del allh
            ref_m, ref_o = h[:N_VALID_TOK].mean(0), h[:N_ONSET_TOK].mean(0)
            f_m = E[v][r, 8, 0].astype(np.float32); f_o = E[v][r, 8, 1].astype(np.float32)
            nb = r + 1 if r + 1 < len(M) else r - 1
            recs.append(dict(version=v, row=r, clip_id=M.clip_id[r], rel_err_L32_mean=rel(f_m, ref_m),
                             rel_err_L32_onset=rel(f_o, ref_o),
                             rel_err_neighbour_row_control=rel(E[v][nb, 8, 0].astype(np.float32), ref_m)))
    for d in recs:
        log.info(f"d6 row: {d}")
    d6 = dict(rows=rows6, recompute=recs,
              max_rel_err_L32_mean=float(max(d["rel_err_L32_mean"] for d in recs)),
              max_rel_err_L32_onset=float(max(d["rel_err_L32_onset"] for d in recs)),
              min_rel_err_neighbour_control=float(min(d["rel_err_neighbour_row_control"] for d in recs)))
    d6["pass_"] = bool(d6["max_rel_err_L32_mean"] <= 1e-2 and d6["max_rel_err_L32_onset"] <= 1e-2)
    log.info("d6: " + json.dumps({k: v for k, v in d6.items() if k != "recompute"}))
    summ["d6"] = d6
    save_summary(summ)
    log.info("VERIFY_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["checks", "extract", "verify"], required=True)
    ap.add_argument("--versions", default="raw,norm")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="debug only: extract the first N rows into _tmp_ files")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tmp_dir", default=os.environ.get("RI_TMP_DIR", "/tmp"), help="output directory for --limit debugging")
    args = ap.parse_args()
    log = get_logger()
    log.info(f"stage={args.stage} args={vars(args)}")
    {"checks": stage_checks, "extract": stage_extract, "verify": stage_verify}[args.stage](args, log)


if __name__ == "__main__":
    main()
