#!/usr/bin/env python
"""ri_extract_ast.py -- RealImpact multi-encoder comparison: AST features.

Input outputs/ri/clips_{raw,norm}.npy ((20400, 32000) float32, 16 kHz, 2 s, row order = data/manifest_realimpact_full.csv)
Model: transformers ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593") (ImageNet init + AudioSet fine-tuning)
Input: ASTFeatureExtractor (128-mel kaldi fbank 25 ms / 10 ms, (fbank - mean) / (2*std), padded to 1024 frames; sampling_rate=16000)
tokens: 13 hidden_states (0 = embedding output incl. cls/dist/pos, 1..12 = encoder layer outputs; L12 is before the final layernorm)
       after removing the first 2 tokens (cls, distillation) 1212 patch tokens = 12 frequency x 101 time patches;
       the token -> (time patch, frequency patch) map is measured by experiment b2 of --stage checks (non-zero localisation)
       and asserted again during extraction.
       time patch p covers frames 10p..10p+15; valid = 10p+15 <= n_frames-1 (2 s -> 198 frames -> p = 0..18, 19 patches).
pools: pool 0 = mean (all valid tokens: 19 x 12 = 228)
       pool 1 = onset (time patches p = 0..3, (10*3+15)*10+25 = 475 ms <= 500 ms; 4 x 12 = 48 tokens)
Outputs: outputs/ri/emb_ast_{raw,norm}.npy (20400, 13, 2, 768) float16; outputs/ri/extract_ast.log; outputs/ri/extract_ast_summary.json
Stages:
  --stage checks   b1 (frame count / padding / normalisation), b2 (token order), b6 (ASTForAudioClassification top-3)
  --stage extract  full extraction (existing files are not overwritten)
  --stage verify   b3 (inf/nan, not constant), b4 (same/different object cosine), b5 (row order: independent recomputation + clip check)
"""
import os, sys, json, time, argparse, hashlib
import numpy as np

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
OUT = os.path.join(ROOT, "outputs/ri")
MAN = os.path.join(ROOT, "data/manifest_realimpact_full.csv")
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000
N_PREFIX = 2
T_STRIDE, F_STRIDE, PATCH = 10, 10, 16
ONSET_MAX_P = 3
SUMM = os.path.join(OUT, "extract_ast_summary.json")


def get_logger():
    import logging
    lg = logging.getLogger("ri_extract_ast")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(OUT, "extract_ast.log"))):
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
    torch.backends.cudnn.enabled = False
    return torch


def load_fe():
    from transformers import ASTFeatureExtractor
    return ASTFeatureExtractor.from_pretrained(MODEL_ID)


def load_model(device):
    from transformers import ASTModel
    m = ASTModel.from_pretrained(MODEL_ID).to(device).eval()
    return m


def fe_batch(fe, X):
    """X: (B, 32000) float32 -> torch (B, 1024, 128) float32 via ASTFeatureExtractor."""
    out = fe([np.asarray(x, dtype=np.float32) for x in X], sampling_rate=SR, return_tensors="pt")
    return out["input_values"]


def pad_value(fe):
    return float((fe.padding_value - fe.mean) / (fe.std * 2)) if fe.do_normalize else float(fe.padding_value)


def n_real_frames(iv, padv):
    """iv (B,1024,128) -> number of leading non-pad frames per row (pad rows = all values == padv)."""
    import torch
    is_pad = (iv == padv).all(-1)
    real = (~is_pad).int()
    first_pad = torch.where(is_pad.any(1), is_pad.int().argmax(1), torch.full_like(is_pad[:, 0], iv.shape[1], dtype=torch.long))
    after = torch.arange(iv.shape[1]).unsqueeze(0) >= first_pad.unsqueeze(1)
    assert int((real.bool() & after).sum()) == 0
    return first_pad


def token_map_experiment(model, device, n_frames_total=1024, n_mel=128):
    """b2: locate the tokens of the patch_embeddings output that differ from the all-zero input baseline and derive the token -> (t, f) map."""
    torch = setup_torch()
    pe = model.embeddings.patch_embeddings
    base = torch.zeros(1, n_frames_total, n_mel, device=device)

    def changed(x):
        with torch.no_grad():
            d = (pe(x) - pe(base)).abs().sum(-1)[0]
        return torch.nonzero(d > 1e-6).flatten().cpu().tolist()

    res = {}
    probes = {
        "frames_0_15_all_mel": (slice(0, 16), slice(0, n_mel)),
        "frames_0_9_all_mel": (slice(0, 10), slice(0, n_mel)),
        "frames_1006_1015_all_mel": (slice(1006, 1016), slice(0, n_mel)),
        "frames_1016_1023_all_mel": (slice(1016, 1024), slice(0, n_mel)),
        "all_frames_mel_0_9": (slice(0, n_frames_total), slice(0, 10)),
        "all_frames_mel_118_127": (slice(0, n_frames_total), slice(118, 128)),
        "frame_0_9_mel_0_9": (slice(0, 10), slice(0, 10)),
        "frame_0_9_mel_118_127": (slice(0, 10), slice(118, 128)),
        "frame_1006_1015_mel_0_9": (slice(1006, 1016), slice(0, 10)),
    }
    for k, (ts, fs) in probes.items():
        x = base.clone(); x[0, ts, fs] = 1.0
        res[k] = changed(x)
    with torch.no_grad():
        n_tok = pe(base).shape[1]
    n_t = (n_frames_total - PATCH) // T_STRIDE + 1
    n_f = (n_mel - PATCH) // F_STRIDE + 1
    return res, n_tok, n_t, n_f


def derive_mapping(res, n_tok, n_t, n_f):
    """Infer the flattening order from the experiment; returns (token_t, token_f, order)."""
    freq_outer_t = np.arange(n_tok) % n_t
    freq_outer_f = np.arange(n_tok) // n_t
    time_outer_t = np.arange(n_tok) // n_f
    time_outer_f = np.arange(n_tok) % n_f
    for order, tt, ff in (("freq_outer(k = f*n_t + t)", freq_outer_t, freq_outer_f),
                          ("time_outer(k = t*n_f + f)", time_outer_t, time_outer_f)):
        exp = {
            "frames_0_15_all_mel": np.where(tt <= 1)[0],
            "frames_0_9_all_mel": np.where(tt == 0)[0],
            "frames_1016_1023_all_mel": np.where(tt == n_t - 1)[0] if (n_t - 1) * T_STRIDE + PATCH - 1 >= 1016 else np.array([], int),
            "all_frames_mel_0_9": np.where(ff == 0)[0],
            "all_frames_mel_118_127": np.where(ff == n_f - 1)[0],
            "frame_0_9_mel_0_9": np.where((tt == 0) & (ff == 0))[0],
            "frame_0_9_mel_118_127": np.where((tt == 0) & (ff == n_f - 1))[0],
            "frame_1006_1015_mel_0_9": np.where((tt == n_t - 1) & (ff == 0))[0],
            "frames_1006_1015_all_mel": np.where(tt == n_t - 1)[0],
        }
        if all(sorted(res[k]) == sorted(exp[k].tolist()) for k in exp):
            return tt, ff, order
    raise RuntimeError("token order matches neither freq_outer nor time_outer; see b2 results")


def stage_checks(args, log):
    torch = setup_torch()
    import pandas as pd
    import transformers
    summ = load_summary()
    fe = load_fe()
    M = pd.read_csv(MAN)
    clips = {v: np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    rows = [0, 10200, 20399]
    padv = pad_value(fe)
    fe_cfg = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in fe.to_dict().items()}
    b1 = dict(fe_config=fe_cfg, rows=rows, clip_ids=[M.clip_id[r] for r in rows], expected_pad_value_normalized=padv)
    try:
        import torchaudio
        import torchaudio.compliance.kaldi as ta_kaldi
        b1["torchaudio"] = torchaudio.__version__
    except Exception as e:
        ta_kaldi = None
        b1["torchaudio"] = f"unavailable: {e!r}"
    import transformers.models.audio_spectrogram_transformer.feature_extraction_audio_spectrogram_transformer as fe_mod
    b1["fe_is_speech_compliance_kaldi_available"] = bool(getattr(fe_mod, "is_speech_available", lambda: None)()) if hasattr(fe_mod, "is_speech_available") else None
    per = []
    for v in ("raw", "norm"):
        X = np.stack([np.asarray(clips[v][r]) for r in rows])
        iv = fe_batch(fe, X)
        nf = n_real_frames(iv, padv)
        for i, r in enumerate(rows):
            real = iv[i, : int(nf[i])]
            pad = iv[i, int(nf[i]):]
            d = dict(version=v, row=r, shape=list(iv[i].shape), n_real_frames=int(nf[i]),
                     n_pad_frames=int(pad.shape[0]), pad_unique=sorted(set(np.round(pad.numpy().ravel(), 7).tolist()))[:5],
                     real_mean=float(real.mean()), real_std=float(real.std()),
                     real_min=float(real.min()), real_max=float(real.max()))
            if ta_kaldi is not None:
                w = torch.from_numpy(X[i]).unsqueeze(0)
                fb = ta_kaldi.fbank(w, htk_compat=True, sample_frequency=SR, use_energy=False, window_type="hanning",
                                    num_mel_bins=128, dither=0.0, frame_shift=10)
                ref = (fb - fe.mean) / (fe.std * 2)
                d["kaldi_ref_frames"] = int(fb.shape[0])
                d["maxabs_vs_independent_kaldi_fbank_norm"] = float((ref - real).abs().max()) if ref.shape == real.shape else None
            per.append(d)
    b1["per_clip"] = per
    b1["expected_n_frames_formula"] = 1 + (32000 - 400) // 160
    log.info("b1: " + json.dumps({k: v for k, v in b1.items() if k != "per_clip"}))
    for d in per:
        log.info(f"b1 clip: {d}")
    summ["b1"] = b1
    model = load_model(args.device)
    res, n_tok, n_t, n_f = token_map_experiment(model, args.device)
    tt, ff, order = derive_mapping(res, n_tok, n_t, n_f)
    with torch.no_grad():
        hs = model(torch.zeros(1, 1024, 128, device=args.device), output_hidden_states=True).hidden_states
    b2 = dict(n_patch_tokens=n_tok, n_time_patches=n_t, n_freq_patches=n_f, hidden_state_tokens=int(hs[0].shape[1]),
              n_hidden_states=len(hs), inferred_order=order,
              probe_nonzero_token_idx={k: (v if len(v) <= 30 else v[:15] + ["..."] + v[-15:]) for k, v in res.items()},
              probe_nonzero_count={k: len(v) for k, v in res.items()})
    log.info("b2: " + json.dumps(b2))
    summ["b2"] = b2
    X = np.asarray(clips["norm"][rows[1]:rows[1] + 1])
    iv = fe_batch(fe, X)
    with torch.no_grad():
        hg = model(iv.to(args.device), output_hidden_states=True).hidden_states
        mc = load_model("cpu")
        hc = mc(iv, output_hidden_states=True).hidden_states
    gc = [float((a.cpu() - b).abs().max() / b.abs().max()) for a, b in zip(hg, hc)]
    summ["gpu_vs_cpu"] = dict(row=rows[1], cudnn_enabled=bool(torch.backends.cudnn.enabled),
                              cudnn_version=torch.backends.cudnn.version(),
                              max_rel_absdiff_per_layer=gc, max_over_layers=max(gc))
    log.info(f"gpu_vs_cpu: {summ['gpu_vs_cpu']}")
    del mc
    from transformers import ASTForAudioClassification
    clf = ASTForAudioClassification.from_pretrained(MODEL_ID).to(args.device).eval()
    lab = clf.config.id2label
    rng = np.random.default_rng(0)
    b6rows = sorted(rng.choice(len(M), 3, replace=False).tolist())
    b6 = dict(rows=b6rows, results=[])
    for v in ("norm", "raw"):
        X = np.stack([np.asarray(clips[v][r]) for r in b6rows])
        iv = fe_batch(fe, X).to(args.device)
        with torch.no_grad():
            p = torch.sigmoid(clf(iv).logits).cpu().numpy()
        for i, r in enumerate(b6rows):
            top = np.argsort(-p[i])[:3]
            b6["results"].append(dict(version=v, row=r, clip_id=M.clip_id[r], material=M.material_v2[r],
                                      top3=[(lab[int(j)], round(float(p[i, j]), 4)) for j in top]))
    for d in b6["results"]:
        log.info(f"b6: {d}")
    summ["b6"] = b6
    summ.update(dict(model_id=MODEL_ID, transformers=transformers.__version__, torch=torch.__version__))
    save_summary(summ)
    log.info("CHECKS_DONE")


def run_ast(model, fe, clips, bs, device, log, tag, tok_t, tok_f, padv):
    torch = setup_torch()
    n = clips.shape[0]
    out = np.zeros((n, 13, 2, 768), dtype=np.float16)
    stats = dict(max_abs_fp32=0.0, n_inf_fp32=0, n_nan_fp32=0, n_real_frames=set())
    t0 = time.time()
    tok_t_t = torch.as_tensor(tok_t, device=device)
    idx_cache = {}
    for s in range(0, n, bs):
        e = min(s + bs, n)
        iv = fe_batch(fe, clips[s:e])
        nf = n_real_frames(iv, padv)
        uniq = sorted(set(nf.tolist()))
        stats["n_real_frames"].update(uniq)
        assert len(uniq) == 1, uniq
        nfr = uniq[0]
        if nfr not in idx_cache:
            n_valid_t = (nfr - 1 - (PATCH - 1)) // T_STRIDE + 1
            valid = torch.nonzero(tok_t_t < n_valid_t).flatten()
            onset = torch.nonzero(tok_t_t <= ONSET_MAX_P).flatten()
            idx_cache[nfr] = (valid, onset, n_valid_t)
            log.info(f"{tag}: n_real_frames={nfr} -> valid time patches={n_valid_t}, "
                     f"mean tokens={len(valid)}, onset tokens={len(onset)}")
        valid, onset, _ = idx_cache[nfr]
        with torch.no_grad():
            hs = model(iv.to(device), output_hidden_states=True).hidden_states
            assert len(hs) == 13
            H = torch.stack([h[:, N_PREFIX:, :] for h in hs], 1)
            P = torch.stack([H[:, :, valid, :].mean(2), H[:, :, onset, :].mean(2)], 2).float()
            stats["max_abs_fp32"] = max(stats["max_abs_fp32"], float(P.abs().max()))
            stats["n_inf_fp32"] += int(torch.isinf(P).sum())
            stats["n_nan_fp32"] += int(torch.isnan(P).sum())
        out[s:e] = P.cpu().numpy().astype(np.float16)
        if (s // bs) % 20 == 0:
            log.info(f"{tag}: {e}/{n} ({time.time()-t0:.1f}s)")
    stats["n_real_frames"] = sorted(stats["n_real_frames"])
    return out, time.time() - t0, stats, {k: dict(n_valid_time_patches=v[2], n_mean_tokens=len(v[0]), n_onset_tokens=len(v[1]))
                                          for k, v in idx_cache.items()}


def stage_extract(args, log):
    torch = setup_torch()
    import transformers
    summ = load_summary()
    fe = load_fe()
    model = load_model(args.device)
    res, n_tok, n_t, n_f = token_map_experiment(model, args.device)
    tok_t, tok_f, order = derive_mapping(res, n_tok, n_t, n_f)
    log.info(f"token order (measured): {order}; n_tok={n_tok} n_t={n_t} n_f={n_f}")
    padv = pad_value(fe)
    summ.update(dict(model_id=MODEL_ID, transformers=transformers.__version__, torch=torch.__version__,
                     batch_size=args.batch_size, device=args.device,
                     cuda_device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     precision="fp32 (TF32 disabled)", attn_implementation=getattr(model.config, "_attn_implementation", None),
                     token_order=order, n_time_patches=n_t, n_freq_patches=n_f,
                     fe_params=dict(num_mel_bins=fe.num_mel_bins, max_length=fe.max_length, mean=fe.mean, std=fe.std,
                                    do_normalize=fe.do_normalize, padding_value=fe.padding_value,
                                    normalization="(fbank - mean) / (2*std)", pad_value_after_norm=padv,
                                    sampling_rate=fe.sampling_rate),
                     emb_layout=("ast: (N, 13 layers [0=embeddings output incl. cls/dist/pos, 1..12 = encoder layer outputs; "
                                 "L12 is before final layernorm], 2 pools [0=mean over valid tokens (time patches p with 10p+15<=n_frames-1), "
                                 "1=onset time patches p=0..3 (<=475 ms)], 768) float16; cls+dist tokens removed")))
    save_summary(summ)
    for v in args.versions.split(","):
        fn = f"emb_ast_{v}.npy"
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            log.info(f"{fn} exists, skip"); continue
        clips = np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r")
        log.info(f"start {fn}")
        arr, dt, st, pool_info = run_ast(model, fe, clips, args.batch_size, args.device, log, fn, tok_t, tok_f, padv)
        np.save(p, arr)
        summ["files"][fn] = dict(shape=list(arr.shape), dtype=str(arr.dtype), seconds=round(dt, 1),
                                 nan_count=int(np.isnan(arr).sum()), inf_count=int(np.isinf(arr).sum()),
                                 max_abs_fp32_before_cast=st["max_abs_fp32"], nan_fp32=st["n_nan_fp32"],
                                 inf_fp32=st["n_inf_fp32"], n_real_frames=st["n_real_frames"],
                                 pooling={str(k): v for k, v in pool_info.items()})
        log.info(f"{fn}: {summ['files'][fn]}")
        save_summary(summ)
    log.info("RI_EXTRACT_AST_DONE")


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
    E = {v: np.load(os.path.join(OUT, f"emb_ast_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    b3 = {}
    for v, A in E.items():
        a = np.asarray(A)
        std_min = {}
        for L in range(13):
            for pl in range(2):
                sd = a[:, L, pl, :].astype(np.float32).std(0)
                std_min[f"L{L}_p{pl}"] = dict(mean_std=float(sd.mean()), min_std=float(sd.min()),
                                              n_dims_std0=int((sd == 0).sum()))
        b3[v] = dict(shape=list(a.shape), dtype=str(a.dtype), n_nan=int(np.isnan(a).sum()), n_inf=int(np.isinf(a).sum()),
                     max_abs=float(np.abs(a.astype(np.float32)).max()),
                     min_over_layerpool_of_mean_std=float(min(d["mean_std"] for d in std_min.values())),
                     total_dims_std0=int(sum(d["n_dims_std0"] for d in std_min.values())),
                     per_layer_pool=std_min)
        del a
    log.info("b3: " + json.dumps({v: {k: x for k, x in d.items() if k != "per_layer_pool"} for v, d in b3.items()}))
    summ["b3"] = b3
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

    def cos(A, pairs, L=12, pl=0):
        x = np.stack([A[i, L, pl].astype(np.float32) for i, _ in pairs])
        y = np.stack([A[j, L, pl].astype(np.float32) for _, j in pairs])
        return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))

    b4 = dict(seed=0, n_same=200, n_diff=200, layer=12, pool="mean")
    for v, A in E.items():
        cs, cd = cos(A, same), cos(A, diff)
        b4[v] = dict(same_mean=float(cs.mean()), diff_mean=float(cd.mean()), same_std=float(cs.std()), diff_std=float(cd.std()),
                     gap=float(cs.mean() - cd.mean()), pass_=bool(cs.mean() > cd.mean()))
        pb = os.path.join(OUT, f"emb_beats_{v}.npy")
        if os.path.exists(pb):
            B = np.load(pb, mmap_mode="r")
            bs_, bd_ = cos(B, same), cos(B, diff)
            b4[v]["reference_beats_same_mean"] = float(bs_.mean()); b4[v]["reference_beats_diff_mean"] = float(bd_.mean())
    log.info("b4: " + json.dumps(b4))
    summ["b4"] = b4
    fe = load_fe()
    model = load_model(args.device)
    res, n_tok, n_t, n_f = token_map_experiment(model, args.device)
    tok_t, _, order = derive_mapping(res, n_tok, n_t, n_f)
    padv = pad_value(fe)
    rng5 = np.random.default_rng(1)
    rows5 = sorted(rng5.choice(len(M), 5, replace=False).tolist())
    clips = {v: np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    recs = []
    for v in ("raw", "norm"):
        for r in rows5:
            iv = fe_batch(fe, np.asarray(clips[v][r:r + 1]))
            nfr = int(n_real_frames(iv, padv)[0])
            n_valid_t = (nfr - PATCH) // T_STRIDE + 1
            valid = np.where(tok_t < n_valid_t)[0]; onset = np.where(tok_t <= ONSET_MAX_P)[0]
            with torch.no_grad():
                h = model(iv.to(args.device), output_hidden_states=True).hidden_states[12][0, N_PREFIX:].float().cpu().numpy()
            ref_m, ref_o = h[valid].mean(0), h[onset].mean(0)
            f_m = E[v][r, 12, 0].astype(np.float32); f_o = E[v][r, 12, 1].astype(np.float32)
            nb = r + 1 if r + 1 < len(M) else r - 1
            wrong = E[v][nb, 12, 0].astype(np.float32)
            rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
            recs.append(dict(version=v, row=r, clip_id=M.clip_id[r], rel_err_L12_mean=rel(f_m, ref_m),
                             rel_err_L12_onset=rel(f_o, ref_o), rel_err_neighbour_row_control=rel(wrong, ref_m)))
    for d in recs:
        log.info(f"b5 row: {d}")
    meta = json.load(open(os.path.join(OUT, "clips_meta.json")))
    raw = np.load(os.path.join(OUT, "clips_raw.npy"), mmap_mode="r")
    peaks = np.empty(len(M), np.float32)
    for s in range(0, len(M), 2000):
        peaks[s:s + 2000] = np.abs(np.asarray(raw[s:s + 2000])).max(1)
    src_chk = []
    try:
        from scipy.signal import resample_poly
        H0 = (os.environ.get("DATA_ROOT", ".") + "/RealImpact/hit0")
        g_all = meta["g_all"]
        for r in rows5[:3]:
            m = M.iloc[r]
            x = np.load(f"{H0}/{m['name']}_hit0.npy", mmap_mode="r")[m.hit0_row, :96000].astype(np.float64)
            y = resample_poly(x, 1, 3)
            src_chk.append(dict(row=r, maxabs_err_raw=float(np.abs(raw[r] - y * g_all).max()),
                                maxabs_err_norm=float(np.abs(clips["norm"][r] - y * 0.95 / np.abs(y).max()).max())))
    except Exception as e:
        src_chk.append(dict(error=repr(e)))
    b5 = dict(rows=rows5, recompute=recs,
              max_rel_err_L12_mean=float(max(d["rel_err_L12_mean"] for d in recs)),
              max_rel_err_L12_onset=float(max(d["rel_err_L12_onset"] for d in recs)),
              min_rel_err_neighbour_control=float(min(d["rel_err_neighbour_row_control"] for d in recs)),
              clips_meta_has_md5=any("md5" in k for k in meta),
              raw_peak_argmax=int(peaks.argmax()), clips_meta_max_peak_row=int(meta["max_peak_row"]),
              raw_peak_argmax_clip_id=str(M.clip_id[int(peaks.argmax())]), clips_meta_max_peak_clip_id=meta["max_peak_clip_id"],
              source_rederive=src_chk,
              clips_md5={v: md5_file(os.path.join(OUT, f"clips_{v}.npy")) for v in ("raw", "norm")},
              emb_md5={v: md5_file(os.path.join(OUT, f"emb_ast_{v}.npy")) for v in ("raw", "norm")},
              manifest_md5=md5_file(MAN), manifest_n_rows=int(len(M)))
    log.info("b5: " + json.dumps({k: v for k, v in b5.items() if k != "recompute"}))
    summ["b5"] = b5
    save_summary(summ)
    log.info("VERIFY_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["checks", "extract", "verify"], required=True)
    ap.add_argument("--versions", default="raw,norm")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    log = get_logger()
    log.info(f"stage={args.stage} args={vars(args)}")
    {"checks": stage_checks, "extract": stage_extract, "verify": stage_verify}[args.stage](args, log)


if __name__ == "__main__":
    main()
