#!/usr/bin/env python
"""ri_extract_qwenomni.py -- RealImpact multi-encoder comparison: Qwen2.5-Omni audio tower features.

Input outputs/ri/clips_{raw,norm}.npy ((20400, 32000) float32, 16 kHz, 2 s, row order = data/manifest_realimpact_full.csv)
Model: thinker.audio_tower of Qwen/Qwen2.5-Omni-7B (transformers Qwen2_5OmniAudioEncoder, config.thinker_config.audio_config).
  Weights: only the shards of model.safetensors.index.json that contain "thinker.audio_tower." keys are downloaded
  (model-00001-of-00005); those keys are read with safetensors, the prefix is stripped and load_state_dict(strict=True) is used;
  the 7B language model is never built. Stored dtype bf16; this script runs in fp32 (lossless upcast), TF32 off.
Front end (measured from the transformers source, see e2 of --stage checks):
  Qwen2_5OmniProcessor.__call__ forces audio_kwargs padding="max_length", return_attention_mask=True, sampling_rate=16000,
  WhisperFeatureExtractor(preprocessor_config: feature_size=128, n_fft=400, hop=160, chunk_length=300, n_samples=4800000)
  -> waveform zero-padded to 300 s (4.8M samples), log10-mel, [:, :-1], max-8 floor over the whole input, (x+4)/4;
  thinker.get_audio_features then keeps only the first 200 frames (2 s) via feature_attention_mask, so the tower never sees padding.
  The main path uses the official call (padding="max_length", default n_samples); the summary records the difference to a
  fast variant padded to 3 s on the first 200 frames.
Encoder: official forward (feature_lens=200, aftercnn_lens=100). n_window=100 -> chunks of 200 frames, a 2-s clip is one chunk;
  conv1(k3,p1)+gelu -> conv2(k3,s2,p1)+gelu -> + sinusoid pos[0:100] = layer 0 (forward_pre_hook on the input of layers[0]);
  outputs of the 32 encoder layers = layers 1..32 (forward_hook); layers {0,4,...,32} are kept (9 layers, d=1280),
  all before avg_pooler / ln_post / proj.
Pools: pool 0 = mean (all 100 tokens, 50 Hz); pool 1 = onset (first 25 tokens, 0.5 s).
Outputs: outputs/ri/emb_qwenomni_{raw,norm}.npy (20400, 9, 2, 1280) float16; outputs/ri/emb_qwenomni_layer_map.json;
      outputs/ri/extract_qwenomni.log; outputs/ri/extract_qwenomni_summary.json
Stages:
  --stage download  logs the shard list and sizes, downloads only the shards with the audio tower
  --stage checks    e1 (strict load), e2 (front end), e3 (token time alignment), e8 (L0 cosine vs the whisper-large-v3 encoder)
  --stage extract   full extraction (existing files are not overwritten)
  --stage verify    e4 (nan/inf, not constant), e5 (same/different object cosine), e6 (row order), e7 (independent L32 on 5 rows)
"""
import os, sys, json, time, argparse, hashlib

os.environ["HF_HOME"] = (os.environ.get("MODEL_ROOT", ".") + "/hf")
import numpy as np

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
OUT = os.path.join(ROOT, "outputs/ri")
MAN = os.path.join(ROOT, "data/manifest_realimpact_full.csv")
MD5_REF = os.path.join(ROOT, "plans/.ref_multi_encoder_md5_before.txt")
MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
WHISPER_ID = "openai/whisper-large-v3"
PREFIX = "thinker.audio_tower."
SR = 16000
N_SAMP = 32000
N_FRAMES = 200
N_TOK = 100
N_ONSET = 25
STORE_LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]
LAYER_MAP = {str(i): L for i, L in enumerate(STORE_LAYERS)}
D = 1280
SUMM = os.path.join(OUT, "extract_qwenomni_summary.json")
LOGF = os.path.join(OUT, "extract_qwenomni.log")


def get_logger():
    import logging
    lg = logging.getLogger("ri_extract_qwenomni")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(LOGF), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); lg.addHandler(h)
    lg.propagate = False
    return lg


def load_summary():
    return json.load(open(SUMM)) if os.path.exists(SUMM) else {"files": {}}


def save_summary(s):
    json.dump(s, open(SUMM, "w"), indent=2, default=str)


def setup_torch():
    import torch
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def md5_file(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audio_shards():
    from huggingface_hub import hf_hub_download
    idx = json.load(open(hf_hub_download(MODEL_ID, "model.safetensors.index.json", revision=REVISION)))
    wm = idx["weight_map"]
    keys = sorted(k for k in wm if k.startswith(PREFIX))
    shards = sorted(set(wm[k] for k in keys))
    return keys, shards, len(wm)


def stage_download(args, log):
    from huggingface_hub import hf_hub_download, HfApi
    summ = load_summary()
    keys, shards, n_all = audio_shards()
    info = HfApi().model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    meta = {s.rfilename: dict(size=s.size) for s in info.siblings}
    all_st = {k: v for k, v in meta.items() if k.endswith(".safetensors")}
    log.info(f"index: {n_all} keys total, {len(keys)} keys with prefix {PREFIX!r}; shards needed = {shards}")
    for k, v in sorted(all_st.items()):
        log.info(f"  shard {k}: {v['size']} bytes ({v['size']/1e9:.3f} GB) needed={k in shards}")
    tot = sum(all_st[s]["size"] for s in shards)
    log.info(f"will download {len(shards)} shard(s), total {tot} bytes ({tot/1e9:.3f} GB) of {sum(v['size'] for v in all_st.values())/1e9:.3f} GB")
    dl = []
    for s in shards:
        t0 = time.time()
        p = hf_hub_download(MODEL_ID, s, revision=REVISION)
        sz = os.path.getsize(p)
        ok = sz == all_st[s]["size"]
        dl.append(dict(file=s, path=p, size=sz, ok=ok, seconds=round(time.time() - t0, 1)))
        log.info(f"downloaded {dl[-1]}")
        assert ok, dl[-1]
    summ["download"] = dict(model_id=MODEL_ID, revision=REVISION, n_index_keys=n_all, n_audio_tower_keys=len(keys),
                            shards_needed=shards, all_safetensors_sizes={k: v["size"] for k, v in all_st.items()},
                            downloaded=dl, total_bytes=tot)
    save_summary(summ)
    log.info("DOWNLOAD_DONE")


def load_audio_config():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION)
    return cfg.thinker_config.audio_config


def load_encoder(device, attn="sdpa", return_info=False):
    """Build Qwen2_5OmniAudioEncoder (fp32), read thinker.audio_tower.* from the shards and load strictly."""
    torch = setup_torch()
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    acfg = load_audio_config()
    acfg._attn_implementation = attn
    torch.manual_seed(0)
    enc = Qwen2_5OmniAudioEncoder(acfg)
    keys, shards, _ = audio_shards()
    sd, src_dtypes = {}, set()
    for s in shards:
        p = hf_hub_download(MODEL_ID, s, revision=REVISION, local_files_only=True)
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                if k.startswith(PREFIX):
                    t = f.get_tensor(k)
                    src_dtypes.add(str(t.dtype))
                    sd[k[len(PREFIX):]] = t.float()
    assert len(sd) == len(keys), (len(sd), len(keys))
    res = enc.load_state_dict(sd, strict=True)
    enc = enc.float().to(device).eval()
    info = dict(n_keys_loaded=len(sd), missing_keys=list(res.missing_keys), unexpected_keys=list(res.unexpected_keys),
                source_dtypes=sorted(src_dtypes), run_dtype=str(next(enc.parameters()).dtype),
                n_params=int(sum(p.numel() for p in enc.parameters())),
                non_persistent_buffers=[n for n, _ in enc.named_buffers() if n not in enc.state_dict()],
                attn_implementation=enc.config._attn_implementation,
                audio_config={k: getattr(acfg, k) for k in ("num_mel_bins", "encoder_layers", "encoder_attention_heads",
                                                            "encoder_ffn_dim", "d_model", "n_window", "max_source_positions",
                                                            "output_dim", "scale_embedding", "activation_function")})
    return (enc, info) if return_info else enc


def load_fe():
    from transformers import WhisperFeatureExtractor
    return WhisperFeatureExtractor.from_pretrained(MODEL_ID, revision=REVISION)


def fe_official(fe, X, max_length=None):
    """Same call as the audio branch of Qwen2_5OmniProcessor: padding='max_length', return_attention_mask=True, sampling_rate=16000.
    Returns input_features (B,128,T_pad) and attention_mask (B,T_pad) (torch). max_length=None -> fe.n_samples (official)."""
    kw = dict(sampling_rate=SR, padding="max_length", return_attention_mask=True, return_tensors="pt")
    if max_length is not None:
        kw["max_length"] = max_length
    out = fe([np.asarray(x, dtype=np.float32) for x in X], **kw)
    return out["input_features"], out["attention_mask"]


def select_frames(feat, mask):
    """As thinker.get_audio_features: input_features.permute(0,2,1)[mask.bool()].permute(1,0) -> (128, sum_T)."""
    lens = mask.sum(-1)
    flat = feat.permute(0, 2, 1)[mask.bool()].permute(1, 0)
    return flat, lens


class LayerTap:
    """forward_pre_hook of layers[0] gives layer 0 (after conv+pos), forward_hook of each layer gives layers 1..32; only STORE_LAYERS are kept."""

    def __init__(self, enc):
        self.enc = enc
        self.buf = {}
        self.hs = [enc.layers[0].register_forward_pre_hook(self._pre, with_kwargs=True)]
        for i, lyr in enumerate(enc.layers):
            if (i + 1) in STORE_LAYERS:
                self.hs.append(lyr.register_forward_hook(self._mk(i + 1)))

    def _pre(self, mod, args, kwargs):
        h = args[0] if len(args) else kwargs["hidden_states"]
        self.buf[0] = h.detach()
        cu = kwargs.get("cu_seqlens")
        am = kwargs.get("attention_mask")
        self.attn_info = dict(n_tokens=int(h.shape[0]),
                              cu_seqlens_diffs=sorted(set((cu[1:] - cu[:-1]).tolist())) if cu is not None else None,
                              n_blocks=int(len(cu) - 1) if cu is not None else None,
                              mask_allowed_entries=int((am == 0).sum()) if am is not None else None)

    def _mk(self, L):
        def f(mod, inp, out):
            self.buf[L] = (out[0] if isinstance(out, (tuple, list)) else out).detach()
        return f

    def remove(self):
        for h in self.hs:
            h.remove()


def encode_batch(enc, tap, flat, lens, device):
    """flat (128, sum_T) ; lens (B,) -> dict L -> (B, 100, 1280) fp32 on device"""
    torch = setup_torch()
    aft = (lens - 1) // 2 + 1
    tap.buf = {}
    with torch.no_grad():
        enc(flat.to(device), feature_lens=lens.to(device), aftercnn_lens=aft.to(device))
    B = len(lens)
    assert all(int(a) == N_TOK for a in aft), aft
    out = {}
    for L in STORE_LAYERS:
        h = tap.buf[L]
        assert h.shape == (B * N_TOK, D), (L, h.shape)
        out[L] = h.view(B, N_TOK, D)
    return out


def pool(hd):
    torch = setup_torch()
    return torch.stack([torch.stack([hd[L].mean(1), hd[L][:, :N_ONSET].mean(1)], 1) for L in STORE_LAYERS], 1)


def stage_checks(args, log):
    torch = setup_torch()
    import pandas as pd
    import transformers
    summ = load_summary()
    M = pd.read_csv(MAN)
    clips = {v: np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    rows = [0, 10200, 20399]
    dev = args.device
    enc, info = load_encoder(dev, return_info=True)
    e1 = dict(info, cudnn_enabled=bool(torch.backends.cudnn.enabled), cudnn_version=torch.backends.cudnn.version(),
              download=summ.get("download"))
    e1["pass_"] = (len(info["missing_keys"]) == 0 and len(info["unexpected_keys"]) == 0)
    log.info("e1: " + json.dumps({k: v for k, v in e1.items() if k != "download"}, default=str))
    summ["e1"] = e1
    save_summary(summ)
    fe = load_fe()
    fe_cfg = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in fe.to_dict().items()
              if k != "mel_filters"}
    import inspect
    from transformers.models.qwen2_5_omni import processing_qwen2_5_omni as pmod
    from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import Qwen2_5OmniProcessorKwargs
    e2 = dict(fe_config=fe_cfg, processor_audio_defaults=Qwen2_5OmniProcessorKwargs._defaults["audio_kwargs"],
              processor_forces_padding_max_length=('output_kwargs["audio_kwargs"]["padding"] = "max_length"' in inspect.getsource(pmod)),
              rows=rows, clip_ids=[M.clip_id[r] for r in rows])
    try:
        from transformers import Qwen2_5OmniProcessor
        proc = Qwen2_5OmniProcessor.from_pretrained(MODEL_ID, revision=REVISION)
        X = [np.asarray(clips["norm"][r], dtype=np.float32) for r in rows]
        txt = [proc.audio_bos_token + proc.audio_token + proc.audio_eos_token] * len(rows)
        po = proc(text=txt, audio=X, return_tensors="pt")
        f_off, m_off = fe_official(fe, X)
        n_audio_tok = int((po["input_ids"] == proc.tokenizer.convert_tokens_to_ids(proc.audio_token)).sum(1)[0])
        e2["processor_call"] = dict(input_features_shape=list(po["input_features"].shape),
                                    feature_attention_mask_sum=po["feature_attention_mask"].sum(-1).tolist(),
                                    n_audio_placeholder_tokens_in_text=n_audio_tok,
                                    maxabs_vs_fe_official=float((po["input_features"] - f_off).abs().max()),
                                    mask_equal=bool((po["feature_attention_mask"] == m_off).all()))
    except Exception as e:
        e2["processor_call"] = dict(error=repr(e))
    log.info(f"e2 processor_call: {e2['processor_call']}")
    per = []
    for v in ("raw", "norm"):
        X = np.stack([np.asarray(clips[v][r]) for r in rows])
        t0 = time.time()
        f_off, m_off = fe_official(fe, X)
        t_off = time.time() - t0
        flat, lens = select_frames(f_off, m_off)
        f3, m3 = fe_official(fe, X, max_length=48000)
        flat3, lens3 = select_frames(f3, m3)
        fl = fe(list(X), sampling_rate=SR, padding="longest", return_attention_mask=True, return_tensors="pt")
        for i, r in enumerate(rows):
            full = f_off[i]
            nreal = int(m_off[i].sum())
            real = full[:, :nreal]
            pad = full[:, nreal:]
            fmax = float(full.max())
            d = dict(version=v, row=r, padded_shape=list(full.shape), seconds_fe_batch3=round(t_off, 2),
                     mask_sum=nreal, mask_is_prefix=bool((m_off[i][:nreal] == 1).all() and (m_off[i][nreal:] == 0).all()),
                     real_min=float(real.min()), real_max=float(real.max()), real_mean=float(real.mean()),
                     full_max=fmax, floor_value=float(full.min()), expected_floor=fmax - 2.0,
                     pad_unique_values=sorted(set(np.round(pad.numpy().ravel(), 6).tolist()))[:5],
                     frac_real_at_floor=float((real <= fmax - 2.0 + 1e-6).float().mean()),
                     maxabs_official_vs_pad3s_first200=float((real - flat3[:, i * N_FRAMES:(i + 1) * N_FRAMES]).abs().max()),
                     longest_padding_shape=list(fl["input_features"][i].shape),
                     maxabs_official_vs_nopad_frames0_198=float((real[:, :199] - fl["input_features"][i][:, :199]).abs().max()),
                     maxabs_official_vs_nopad_frame199=float((real[:, 199] - fl["input_features"][i][:, 199]).abs().max()))
            per.append(d)
            log.info(f"e2 clip: {d}")
    rn = []
    Xr = np.stack([np.asarray(clips["raw"][r]) for r in rows]); Xn = np.stack([np.asarray(clips["norm"][r]) for r in rows])
    fr, mr = fe_official(fe, Xr); fn_, mn = fe_official(fe, Xn)
    for i, r in enumerate(rows):
        a = fr[i][:, :N_FRAMES]; b = fn_[i][:, :N_FRAMES]
        dlt = (a - b)
        peak = float(np.abs(Xr[i]).max())
        rn.append(dict(row=r, raw_peak=peak, diff_mean=float(dlt.mean()), diff_std=float(dlt.std()),
                       diff_min=float(dlt.min()), diff_max=float(dlt.max()),
                       expected_offset=float(np.log10(peak / 0.95) / 2.0),
                       raw_max=float(a.max()), norm_max=float(b.max()),
                       raw_frac_at_1em10_clamp=float((a <= (-10.0 + 4) / 4 + 1e-6).float().mean())))
        log.info(f"e2 raw-vs-norm: {rn[-1]}")
    e2["per_clip"] = per
    e2["raw_vs_norm_input"] = rn
    e2["n_frames_2s"] = N_FRAMES
    e2["chunking"] = dict(n_window=int(enc.n_window), chunk_frames=int(enc.n_window * 2),
                          n_chunks_for_200_frames=int(np.ceil(N_FRAMES / (enc.n_window * 2))),
                          tokens_after_cnn=int((N_FRAMES - 1) // 2 + 1),
                          tokens_after_avgpool_to_llm=int(((N_FRAMES - 1) // 2 + 1 - 2) // 2 + 1))
    x4 = torch.randn(128, 400)
    tap = LayerTap(enc)
    hd = encode_batch_any(enc, tap, x4, torch.tensor([400]), dev)
    x2 = x4[:, 200:]
    hd2 = encode_batch_any(enc, tap, x2.contiguous(), torch.tensor([200]), dev)
    e2["chunking"]["4s_second_chunk_L0_equals_standalone_2s_L0_maxabs"] = float((hd[0][100:] - hd2[0]).abs().max())
    e2["chunking"]["4s_second_chunk_L32_equals_standalone_2s_L32_maxabs"] = float((hd[32][100:] - hd2[32]).abs().max())
    tap.remove()
    summ["e2"] = e2
    log.info("e2 summary: " + json.dumps({k: v for k, v in e2.items() if k not in ("per_clip", "raw_vs_norm_input")}, default=str))
    save_summary(summ)
    e3 = {}
    tap = LayerTap(enc)
    base_val = -0.5
    base = torch.full((128, N_FRAMES), base_val)
    hb = encode_batch_any(enc, tap, base, torch.tensor([N_FRAMES]), dev)[0]
    probes = {"frames_0_31(0-0.32s)": (0, 32), "frames_0_1": (0, 2), "frames_100_131": (100, 132), "frames_198_199": (198, 200)}
    for k, (a, b) in probes.items():
        x = base.clone(); x[:, a:b] = 1.0
        h = encode_batch_any(enc, tap, x, torch.tensor([N_FRAMES]), dev)[0]
        ch = torch.nonzero((h - hb).abs().sum(-1) > 1e-5).flatten().cpu().tolist()
        e3[k] = dict(changed_L0_tokens=ch, n=len(ch), first=ch[0] if ch else None, last=ch[-1] if ch else None,
                     expected_range=[max(0, (a - 1 - 1 + 1) // 2), min(N_TOK - 1, (b - 1 + 1 + 1) // 2)])
    rng = np.random.default_rng(0)
    wz = np.zeros(N_SAMP, np.float32)
    wn = wz.copy(); wn[:5120] = rng.standard_normal(5120).astype(np.float32) * 0.1
    ff, mm = fe_official(fe, np.stack([wz, wn]))
    fl, ln = select_frames(ff, mm)
    hh = encode_batch(enc, tap, fl, ln, dev)[0]
    ch = torch.nonzero((hh[1] - hh[0]).abs().sum(-1) > 1e-5).flatten().cpu().tolist()
    fr_ch = torch.nonzero((ff[1, :, :N_FRAMES] - ff[0, :, :N_FRAMES]).abs().sum(0) > 1e-6).flatten().tolist()
    e3["waveform_first_0.32s_noise_vs_silence"] = dict(
        changed_mel_frames=[fr_ch[0], fr_ch[-1], len(fr_ch)], changed_L0_tokens_n=len(ch), last=ch[-1] if ch else None,
        note="not usable for localisation: the max-8 floor over the whole input changes the floor of silent frames with the clip maximum, so all 200 frames and all 100 tokens change")
    bw = (rng.standard_normal(N_SAMP) * 0.05).astype(np.float32)
    bw[30400:30480] += 0.9
    pw = bw.copy(); pw[:5120] = (rng.standard_normal(5120) * 0.05).astype(np.float32)
    ff, mm = fe_official(fe, np.stack([bw, pw]))
    fl, ln = select_frames(ff, mm)
    hh = encode_batch(enc, tap, fl, ln, dev)[0]
    ch = torch.nonzero((hh[1] - hh[0]).abs().sum(-1) > 1e-5).flatten().cpu().tolist()
    fr_ch = torch.nonzero((ff[1, :, :N_FRAMES] - ff[0, :, :N_FRAMES]).abs().sum(0) > 1e-6).flatten().tolist()
    e3["waveform_first_0.32s_changed_fixed_max"] = dict(
        same_clip_max=bool(float(ff[0].max()) == float(ff[1].max())),
        changed_mel_frames=fr_ch, changed_L0_tokens=ch, n=len(ch), last=ch[-1] if ch else None,
        expected_mel_frames="0..33 (frame k window centre 160k, half-width 200 samples; 160*33-200 = 5080 < 5120)",
        expected_tokens="0..17 (conv1 k3 p1 + conv2 k3 s2 p1: token t sees frames 2t-2..2t+2)")
    tap.remove()
    e3["pos_embedding_is_sinusoid_buffer"] = True
    e3["pos_emb_rows_used"] = [0, N_TOK - 1]
    log.info("e3: " + json.dumps(e3))
    summ["e3"] = e3
    save_summary(summ)
    X = np.asarray(clips["norm"][rows[1]:rows[1] + 1])
    f, m = fe_official(fe, X)
    fl, ln = select_frames(f, m)
    tap = LayerTap(enc)
    hg = encode_batch(enc, tap, fl, ln, dev)
    hg = {L: v.cpu() for L, v in hg.items()}
    tap.remove()
    enc_c = load_encoder("cpu")
    tapc = LayerTap(enc_c)
    hc = encode_batch(enc_c, tapc, fl, ln, "cpu")
    tapc.remove()
    gc = {L: float((hg[L] - hc[L]).abs().max() / hc[L].abs().max()) for L in STORE_LAYERS}
    X3 = np.stack([np.asarray(clips["norm"][r]) for r in rows])
    f3, m3 = fe_official(fe, X3)
    fl3, ln3 = select_frames(f3, m3)
    tap = LayerTap(enc)
    hb3 = encode_batch(enc, tap, fl3, ln3, dev)
    tap.remove()
    bi = {L: float((hb3[L][1].cpu() - hg[L][0]).abs().max() / hg[L].abs().max()) for L in STORE_LAYERS}
    summ["gpu_vs_cpu"] = dict(row=rows[1], max_rel_absdiff_per_layer=gc, max_over_layers=max(gc.values()),
                              batch3_vs_single_rel=bi, batch3_vs_single_max=max(bi.values()),
                              cudnn_enabled=bool(torch.backends.cudnn.enabled), cudnn_version=torch.backends.cudnn.version())
    log.info(f"gpu_vs_cpu: {summ['gpu_vs_cpu']}")
    del enc_c
    save_summary(summ)
    try:
        summ["e8"] = check_e8(enc, fe, clips, rows, dev, log)
    except Exception as e:
        import traceback
        summ["e8"] = dict(error=repr(e), tb=traceback.format_exc())
        log.info(f"e8 error: {e!r}")
    summ.update(dict(model_id=MODEL_ID, revision=REVISION, transformers=transformers.__version__, torch=torch.__version__))
    save_summary(summ)
    log.info("CHECKS_DONE")


def encode_batch_any(enc, tap, flat, lens, device):
    """Input of any length (several chunks): returns dict L -> (sum_tokens, D)."""
    torch = setup_torch()
    aft = (lens - 1) // 2 + 1
    tap.buf = {}
    with torch.no_grad():
        enc(flat.float().to(device), feature_lens=lens.to(device), aftercnn_lens=aft.to(device))
    return {L: tap.buf[L] for L in STORE_LAYERS}


def check_e8(enc, fe, clips, rows, dev, log):
    torch = setup_torch()
    from transformers import WhisperFeatureExtractor, WhisperModel
    from huggingface_hub import hf_hub_download
    wfe = WhisperFeatureExtractor.from_pretrained(WHISPER_ID)
    wm = WhisperModel.from_pretrained(WHISPER_ID, torch_dtype=torch.float32)
    wenc = wm.encoder.to(dev).eval()
    del wm
    e8 = dict(whisper_fe=dict(feature_size=wfe.feature_size, n_samples=wfe.n_samples, hop_length=wfe.hop_length,
                              n_fft=wfe.n_fft, chunk_length=wfe.chunk_length),
              mel_filters_maxabs_diff=float(np.abs(wfe.mel_filters - fe.mel_filters).max()),
              whisper_attn=wenc.config._attn_implementation)
    wsd = wenc.state_dict()
    qsd = enc.state_dict()
    name_map = {"conv1.weight": "conv1.weight", "conv2.weight": "conv2.weight"}
    for i in (0, 15, 31):
        for sub in ("self_attn.q_proj.weight", "fc1.weight"):
            name_map[f"layers.{i}.{sub}"] = f"layers.{i}.{sub}"
    name_map["layer_norm.weight(whisper) vs ln_post.weight"] = None
    pd_ = {}
    for q, w in name_map.items():
        if w is None:
            a, b = qsd["ln_post.weight"].float().cpu(), wsd["layer_norm.weight"].float().cpu()
        else:
            a, b = qsd[q].float().cpu(), wsd[w].float().cpu()
        pd_[q] = dict(rel_l2=float((a - b).norm() / b.norm()),
                      cos=float((a.flatten() @ b.flatten()) / (a.norm() * b.norm())))
    e8["param_rel_diff_qwen_vs_whisper"] = pd_
    pe_w = wenc.embed_positions.weight[:N_TOK].float().cpu()
    pe_q = enc.positional_embedding.positional_embedding[:N_TOK].float().cpu()
    e8["pos_emb_first100_maxabs_diff"] = float((pe_w - pe_q).abs().max())
    res = []
    tap = LayerTap(enc)
    for v in ("raw", "norm"):
        X = np.stack([np.asarray(clips[v][r]) for r in rows])
        f, m = fe_official(fe, X)
        fl, ln = select_frames(f, m)
        hq = encode_batch(enc, tap, fl, ln, dev)
        wf = wfe(list(X), sampling_rate=SR, return_tensors="pt")["input_features"]
        with torch.no_grad():
            ho = wenc(wf.to(dev), output_hidden_states=True).hidden_states
        for i, r in enumerate(rows):
            inp_diff = float((wf[i, :, :N_FRAMES] - f[i, :, :N_FRAMES]).abs().max())
            d = dict(version=v, row=r, input_feat_first200_maxabs_diff=inp_diff)
            for L in (0, 4, 16, 32):
                a = hq[L][i].float().cpu(); b = ho[L][i, :N_TOK].float().cpu()
                tokcos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
                am, bm = a.mean(0), b.mean(0)
                d[f"L{L}"] = dict(mean_pool_cos=float((am @ bm) / (am.norm() * bm.norm())),
                                  token_cos_mean=float(tokcos.mean()), token_cos_min=float(tokcos.min()),
                                  token_cos_first99_min=float(tokcos[:99].min()), token_cos_last=float(tokcos[-1]))
            res.append(d)
            log.info(f"e8 clip: {d}")
    tap.remove()
    e8["per_clip"] = res
    e8["L0_mean_pool_cos_min"] = min(d["L0"]["mean_pool_cos"] for d in res)
    e8["L0_token_cos_mean_min"] = min(d["L0"]["token_cos_mean"] for d in res)
    e8["note"] = ("whisper uses 30-s padding + full-sequence attention; qwen only sees 2 s (200 frames, chunk attention); in whisper the conv receptive field of L0 token 99"
                  "includes frame 200 (padding), in qwen it is zero padding inside the chunk, so first99 and the last token are reported separately")
    del wenc
    torch.cuda.empty_cache()
    log.info("e8 summary: " + json.dumps({k: v for k, v in e8.items() if k != "per_clip"}, default=str))
    return e8


def run_qwen(enc, fe, clips, bs, device, log, tag, pad_samples=48000):
    torch = setup_torch()
    n = clips.shape[0]
    out = np.zeros((n, len(STORE_LAYERS), 2, D), dtype=np.float16)
    stats = dict(max_abs_fp32=0.0, n_inf_fp32=0, n_nan_fp32=0, mask_sums=set(), fe_equiv_checked_batches=0, fe_equiv_maxabs=0.0)
    tap = LayerTap(enc)
    t0 = time.time()
    for s in range(0, n, bs):
        e = min(s + bs, n)
        Xb = np.asarray(clips[s:e])
        f, m = fe_official(fe, Xb, max_length=(pad_samples or None))
        flat, lens = select_frames(f, m)
        if pad_samples and (s // bs) % 20 == 0:
            fo, mo = fe_official(fe, Xb)
            flo, lo = select_frames(fo, mo)
            dd = float((flo - flat).abs().max())
            stats["fe_equiv_checked_batches"] += 1
            stats["fe_equiv_maxabs"] = max(stats["fe_equiv_maxabs"], dd)
            assert bool((lo == lens).all()) and dd <= 1e-6, (s, dd)
        stats["mask_sums"].update(set(lens.tolist()))
        assert all(int(x) == N_FRAMES for x in lens), set(lens.tolist())
        hd = encode_batch(enc, tap, flat, lens, device)
        if s == 0:
            B = e - s
            ai = dict(tap.attn_info, batch=B, expected_allowed_entries_block_diag=B * N_TOK * N_TOK,
                      encoder_input_frames=int(flat.shape[1]), encoder_input_frames_per_clip=sorted(set(lens.tolist())))
            ai["pass_"] = (ai["cu_seqlens_diffs"] == [N_TOK] and ai["n_blocks"] == B and ai["n_tokens"] == B * N_TOK
                           and ai["encoder_input_frames"] == B * N_FRAMES
                           and ai["mask_allowed_entries"] in (None, B * N_TOK * N_TOK))
            stats["attn_first_batch"] = ai
            log.info(f"{tag}: attention/padding check first batch: {ai}")
            assert ai["pass_"], ai
        P = pool(hd).float()
        stats["max_abs_fp32"] = max(stats["max_abs_fp32"], float(P.abs().max()))
        stats["n_inf_fp32"] += int(torch.isinf(P).sum())
        stats["n_nan_fp32"] += int(torch.isnan(P).sum())
        out[s:e] = P.cpu().numpy().astype(np.float16)
        if (s // bs) % 20 == 0:
            log.info(f"{tag}: {e}/{n} ({time.time()-t0:.1f}s)")
    tap.remove()
    stats["mask_sums"] = sorted(stats["mask_sums"])
    return out, time.time() - t0, stats


def stage_extract(args, log):
    torch = setup_torch()
    import transformers
    summ = load_summary()
    fe = load_fe()
    enc, info = load_encoder(args.device, return_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    lm = os.path.join(OUT, "emb_qwenomni_layer_map.json")
    if not os.path.exists(lm):
        json.dump(LAYER_MAP, open(lm, "w"), indent=1)
    summ.update(dict(model_id=MODEL_ID, revision=REVISION, transformers=transformers.__version__, torch=torch.__version__,
                     batch_size=args.batch_size, device=args.device,
                     cuda_device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     precision="fp32 (weights stored bf16, upcast), TF32 disabled", attn_implementation=info["attn_implementation"],
                     cudnn_enabled=bool(torch.backends.cudnn.enabled), cudnn_version=torch.backends.cudnn.version(),
                     layer_map=LAYER_MAP, fe_pad_samples_extract=args.fe_pad_samples,
                     fe_params=dict(feature_size=fe.feature_size, n_fft=fe.n_fft, hop_length=fe.hop_length, n_samples=fe.n_samples,
                                    chunk_length=fe.chunk_length, dither=fe.dither, padding="max_length (processor-forced)",
                                    frames_selected_by_feature_attention_mask=N_FRAMES,
                                    normalization="log10(clamp(mel,1e-10)); [:, :-1]; max(x, x.max()-8); (x+4)/4"),
                     emb_layout=("qwenomni: (N, 9 stored layers [i -> real layer 4i; 0 = conv1/conv2/gelu + sinusoid pos "
                                 "(input of layers[0]); 4..32 = encoder layer outputs; all before avg_pooler/ln_post/proj], "
                                 "2 pools [0=mean over 100 tokens (2 s, 50 Hz), 1=onset first 25 tokens (0.5 s)], 1280) float16")))
    save_summary(summ)
    for v in args.versions.split(","):
        fn = f"emb_qwenomni_{v}.npy"
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            log.info(f"{fn} exists, skip"); continue
        clips = np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r")
        log.info(f"start {fn}")
        arr, dt, st = run_qwen(enc, fe, clips, args.batch_size, args.device, log, fn, pad_samples=args.fe_pad_samples)
        tmp = p + ".tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, p)
        summ["files"][fn] = dict(shape=list(arr.shape), dtype=str(arr.dtype), seconds=round(dt, 1),
                                 nan_count=int(np.isnan(arr).sum()), inf_count=int(np.isinf(arr).sum()),
                                 max_abs_fp32_before_cast=st["max_abs_fp32"], nan_fp32=st["n_nan_fp32"],
                                 inf_fp32=st["n_inf_fp32"], mask_sums=st["mask_sums"],
                                 fe_pad_samples=args.fe_pad_samples, fe_equiv_checked_batches=st["fe_equiv_checked_batches"],
                                 fe_equiv_maxabs_vs_official=st["fe_equiv_maxabs"], attn_first_batch=st.get("attn_first_batch"))
        log.info(f"{fn}: {summ['files'][fn]}")
        save_summary(summ)
    log.info("RI_EXTRACT_QWENOMNI_DONE")


def stage_verify(args, log):
    torch = setup_torch()
    import pandas as pd
    summ = load_summary()
    M = pd.read_csv(MAN)
    E = {v: np.load(os.path.join(OUT, f"emb_qwenomni_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    e4 = {}
    for v, A in E.items():
        a = np.asarray(A)
        per = {}
        for i, L in enumerate(STORE_LAYERS):
            for pl in range(2):
                sd = a[:, i, pl, :].astype(np.float32).std(0)
                x = a[:, i, pl, :].astype(np.float32)
                mabs = np.abs(x).mean(0)
                top = np.argsort(-mabs)[:3]
                share = float(((x[:, top[0]] ** 2) / (x ** 2).sum(1)).mean())
                per[f"L{L}_p{pl}"] = dict(mean_std=float(sd.mean()), min_std=float(sd.min()), n_dims_std0=int((sd == 0).sum()),
                                          top3_dims_by_mean_abs=top.tolist(), top3_mean_abs=mabs[top].round(3).tolist(),
                                          median_mean_abs=float(np.median(mabs)), top1_share_of_sq_norm=share)
        e4[v] = dict(shape=list(a.shape), dtype=str(a.dtype), n_nan=int(np.isnan(a).sum()), n_inf=int(np.isinf(a).sum()),
                     max_abs=float(np.abs(a.astype(np.float32)).max()),
                     min_over_layerpool_of_mean_std=float(min(d["mean_std"] for d in per.values())),
                     total_dims_std0=int(sum(d["n_dims_std0"] for d in per.values())), per_layer_pool=per)
        del a
    log.info("e4: " + json.dumps({v: {k: x for k, x in d.items() if k != "per_layer_pool"} for v, d in e4.items()}))
    summ["e4"] = e4
    save_summary(summ)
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

    def cos(A, pairs, Li, pl=0):
        x = np.stack([A[i, Li, pl].astype(np.float32) for i, _ in pairs])
        y = np.stack([A[j, Li, pl].astype(np.float32) for _, j in pairs])
        return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))

    e5 = dict(seed=0, n_same=200, n_diff=200, pool="mean")
    for v, A in E.items():
        e5[v] = {}
        for Li, L in ((8, 32), (4, 16)):
            cs, cd = cos(A, same, Li), cos(A, diff, Li)
            e5[v][f"L{L}"] = dict(same_mean=float(cs.mean()), diff_mean=float(cd.mean()), same_std=float(cs.std()),
                                  diff_std=float(cd.std()), gap=float(cs.mean() - cd.mean()), pass_=bool(cs.mean() > cd.mean()))
        pb = os.path.join(OUT, f"emb_beats_{v}.npy")
        if os.path.exists(pb):
            B = np.load(pb, mmap_mode="r")
            e5[v]["reference_beats_L12"] = dict(same_mean=float(cos(B, same, 12).mean()), diff_mean=float(cos(B, diff, 12).mean()))
    log.info("e5: " + json.dumps(e5))
    summ["e5"] = e5
    save_summary(summ)
    fe = load_fe()
    enc = load_encoder("cpu", attn="eager")
    rng5 = np.random.default_rng(1)
    rows5 = sorted(rng5.choice(len(M), 5, replace=False).tolist())
    clips = {v: np.load(os.path.join(OUT, f"clips_{v}.npy"), mmap_mode="r") for v in ("raw", "norm")}
    F = torch.nn.functional
    recs = []
    for v in ("raw", "norm"):
        for r in rows5:
            f, m = fe_official(fe, np.asarray(clips[v][r:r + 1]))
            x = f[0][:, m[0].bool()]
            assert x.shape == (128, N_FRAMES)
            with torch.no_grad():
                h = F.gelu(enc.conv1(x.unsqueeze(0)))
                h = F.gelu(enc.conv2(h))[0].transpose(0, 1)
                h = h + enc.positional_embedding.positional_embedding[:h.shape[0]]
                cu = torch.tensor([0, h.shape[0]], dtype=torch.int32)
                hs = {0: h}
                for i, lyr in enumerate(enc.layers):
                    h = lyr(h, cu_seqlens=cu, attention_mask=torch.zeros(1, 1, h.shape[0], h.shape[0]))[0]
                    hs[i + 1] = h
            d = dict(version=v, row=r, clip_id=M.clip_id[r])
            rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
            for L, Li in ((32, 8), (16, 4), (0, 0)):
                ref_m = hs[L].mean(0).numpy(); ref_o = hs[L][:N_ONSET].mean(0).numpy()
                d[f"rel_err_L{L}_mean"] = rel(E[v][r, Li, 0].astype(np.float32), ref_m)
                d[f"rel_err_L{L}_onset"] = rel(E[v][r, Li, 1].astype(np.float32), ref_o)
            nb = r + 1 if r + 1 < len(M) else r - 1
            d["rel_err_neighbour_row_control_L32_mean"] = rel(E[v][nb, 8, 0].astype(np.float32), hs[32].mean(0).numpy())
            recs.append(d)
            log.info(f"e7 row: {d}")
    e7 = dict(rows=rows5, path="CPU, eager attention, single clip, manual conv/pos/layer loop (no hooks, no official forward)",
              recompute=recs,
              max_rel_err_L32_mean=float(max(d["rel_err_L32_mean"] for d in recs)),
              max_rel_err_L32_onset=float(max(d["rel_err_L32_onset"] for d in recs)),
              max_rel_err_all=float(max(max(d[k] for k in d if k.startswith("rel_err_L")) for d in recs)),
              min_rel_err_neighbour_control=float(min(d["rel_err_neighbour_row_control_L32_mean"] for d in recs)))
    e7["pass_"] = e7["max_rel_err_L32_mean"] <= 1e-2 and e7["max_rel_err_L32_onset"] <= 1e-2
    log.info("e7: " + json.dumps({k: v for k, v in e7.items() if k != "recompute"}))
    summ["e7"] = e7
    save_summary(summ)
    ref = {}
    for line in open(MD5_REF):
        h, p = line.split()
        ref[p] = h
    meta = json.load(open(os.path.join(OUT, "clips_meta.json")))
    raw = clips["raw"]
    peaks = np.empty(len(M), np.float32)
    for s in range(0, len(M), 2000):
        peaks[s:s + 2000] = np.abs(np.asarray(raw[s:s + 2000])).max(1)
    src_chk = []
    try:
        from scipy.signal import resample_poly
        H0 = (os.environ.get("DATA_ROOT", ".") + "/RealImpact/hit0")
        g_all = meta["g_all"]
        for r in rows5[:3]:
            mrow = M.iloc[r]
            x = np.load(f"{H0}/{mrow['name']}_hit0.npy", mmap_mode="r")[mrow.hit0_row, :96000].astype(np.float64)
            y = resample_poly(x, 1, 3)
            src_chk.append(dict(row=r, maxabs_err_raw=float(np.abs(raw[r] - y * g_all).max()),
                                maxabs_err_norm=float(np.abs(clips["norm"][r] - y * 0.95 / np.abs(y).max()).max())))
    except Exception as e:
        src_chk.append(dict(error=repr(e)))
    cm = {v: md5_file(os.path.join(OUT, f"clips_{v}.npy")) for v in ("raw", "norm")}
    e6 = dict(clips_md5=cm, clips_md5_ref={v: ref.get(f"outputs/ri/clips_{v}.npy") for v in ("raw", "norm")},
              clips_md5_match=all(cm[v] == ref.get(f"outputs/ri/clips_{v}.npy") for v in ("raw", "norm")),
              manifest_md5=md5_file(MAN), manifest_n_rows=int(len(M)),
              raw_peak_argmax=int(peaks.argmax()), clips_meta_max_peak_row=int(meta["max_peak_row"]),
              raw_peak_argmax_clip_id=str(M.clip_id[int(peaks.argmax())]), clips_meta_max_peak_clip_id=meta["max_peak_clip_id"],
              source_rederive=src_chk, e7_neighbour_control_min=e7["min_rel_err_neighbour_control"],
              emb_md5={v: md5_file(os.path.join(OUT, f"emb_qwenomni_{v}.npy")) for v in ("raw", "norm")})
    log.info("e6: " + json.dumps(e6))
    summ["e6"] = e6
    save_summary(summ)
    log.info("VERIFY_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["download", "checks", "extract", "verify"], required=True)
    ap.add_argument("--versions", default="raw,norm")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fe_pad_samples", type=int, default=48000,
                    help="waveform padding length of the front end in the extract stage; 0 = official fe.n_samples (300 s). 48000 is bit-identical to the official call on the first 200 frames (checks e2 and spot-check batches)")
    args = ap.parse_args()
    log = get_logger()
    log.info(f"stage={args.stage} args={vars(args)}")
    {"download": stage_download, "checks": stage_checks, "extract": stage_extract, "verify": stage_verify}[args.stage](args, log)


if __name__ == "__main__":
    main()
