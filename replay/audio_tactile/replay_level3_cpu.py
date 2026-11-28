"""Small-sample end-to-end replay (re-extract features with the released code, apply the released readouts).

Runs on CPU (no GPU needed), about 2-3 minutes:
  audio : 16 central-microphone test clips of distance fold 0 / seed 0 -> BEATs (layer 8, mean pool), log-mel statistics and
          RMS level -> released distance heads; 16 test clips of four-class fold 0 -> BEATs (layer 4, onset pool) -> released
          four-class head. Compared with the released per-clip probabilities.
  tactile: 16 test presses of partition 0 / fold 0 -> pixel baseline features (released input pipeline) -> released per-fold
          PCA + projection W -> cosine scores of all test pairs among them. Compared with the released pair scores.
Requires DATA_ROOT (RealImpact/hit0/<object>_hit0.npy, rct/extracted/...) and MODEL_ROOT (hf/beats/ with the BEATs code and
BEATs_iter3_plus_AS2M.pt). Usage (two conda environments):
  conda activate audio_enc   && python replay/audio_tactile/replay_level3_cpu.py audio
  conda activate touch_probe && python replay/audio_tactile/replay_level3_cpu.py tactile
  conda activate touch_probe && python replay/audio_tactile/replay_level3_cpu.py tactile_sparsh   (needs Sparsh code + weights)
Appends level-3 rows to replay/audio_tactile/replay_errors.csv.
"""
import os, sys, json, tempfile, logging
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.environ["DATA_ROOT"]
sys.path.insert(0, os.path.join(R, "code/audio_tactile/audio/src"))
sys.path.insert(0, os.path.join(R, "code/audio_tactile/tactile/src"))
sys.path.insert(0, os.path.join(R, "code/audio_tactile/tactile/scripts"))
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
MR = os.path.join(R, "manifests/audio_tactile/realimpact")
PA = os.path.join(R, "predictions/audio_tactile/audio")
RA = os.path.join(R, "readouts/audio_tactile/audio")
rows = []
PART = sys.argv[1] if len(sys.argv) > 1 else "audio"


def audio_part():
    import ri_export_clips as EC
    import ri_extract as EX
    import ri_distance_probe as RD
    import common
    man = pd.read_csv(os.path.join(MR, "manifest_realimpact_full.csv"))
    g_all = json.load(open(os.path.join(MR, "clips_meta.json")))["g_all"]
    def clips_for(mrows):
        out = np.zeros((len(mrows), EC.N16), dtype=np.float64)
        for k, r in enumerate(mrows):
            X = np.load(os.path.join(DATA, "RealImpact/hit0", f"{man.name[r]}_hit0.npy"), mmap_mode="r")
            out[k] = EC.resample_rows(X[[man.hit0_row[r]], :EC.N_WIN])[0]
        return (out * g_all).astype(np.float32)
    log = logging.getLogger("l3"); log.addHandler(logging.NullHandler())
    model, _ = common.load_beats(random_init=False, device="cpu")
    def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

    dist = {k: pd.read_csv(f"{PA}/distance_central_mic_linear/{k}_linear.csv") for k in ["beats_raw_mic7_mean_L8", "logmel_raw_mic7_na_L0", "rms_raw_mic7_na_L0"]}
    d0 = dist["beats_raw_mic7_mean_L8"]; d0 = d0[(d0.seed == 0) & (d0.fold == 0)].groupby("distance_mm").head(4).sort_values("manifest_row")
    mrows = d0.manifest_row.to_numpy()
    clips = clips_for(mrows)
    emb, _, _ = EX.run_beats(model, clips, 16, "cpu", log, "l3")
    lm = EX.logmel_batch(clips).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        np.save(os.path.join(td, "c.npy"), clips); rms = RD.compute_rms_db_file(os.path.join(td, "c.npy"))
    feats = {"beats_raw_mic7_mean_L8": emb[:, 8, 0, :].astype(np.float64), "logmel_raw_mic7_na_L0": lm.astype(np.float64),
             "rms_raw_mic7_na_L0": np.asarray(rms, dtype=np.float64).reshape(len(mrows), -1)}
    for k, X in feats.items():
        h = torch.load(f"{RA}/distance_central_mic_linear/{k}_linear_s0_f0.pt", map_location="cpu", weights_only=False)
        p = softmax(((X - h["feat_mean"]) / h["feat_std"]) @ h["coef"].T + h["intercept"])
        ref = dist[k].set_index(["seed", "manifest_row"]).loc[[(0, r) for r in mrows], ["prob_bin0", "prob_bin1", "prob_bin2", "prob_bin3"]].to_numpy()
        rows.append(dict(item=f"Table 17 ({k}, fold 0 seed 0)", level=3, n_samples=len(mrows), max_abs_err=float(np.abs(p - ref).max()),
                         metric_paper="released float16 class probabilities", metric_replay="re-extracted feature + released head",
                         status="ok" if np.abs(p - ref).max() < 5e-3 and (p.argmax(1) == ref.argmax(1)).all() else "check",
                         note=f"argmax agreement {(p.argmax(1) == ref.argmax(1)).mean():.3f}; reference probabilities are float16"))

    mc = pd.read_csv(f"{PA}/material_multiclass_object_heldout_linear/beats_raw_looobj_onset_L4_linear.csv")
    m0 = mc[mc.fold == 0].groupby("object").head(3).head(16).sort_values("manifest_row")
    mrows = m0.manifest_row.to_numpy()
    emb, _, _ = EX.run_beats(model, clips_for(mrows), 16, "cpu", log, "l3")
    X = emb[:, 4, 1, :].astype(np.float64)
    h = torch.load(f"{RA}/material_multiclass_object_heldout_linear/beats_raw_looobj_onset_L4_linear_s0.pt", map_location="cpu", weights_only=False)
    f = [x for x in h["folds"] if x["fold"] == 0][0]
    p = softmax((((torch.from_numpy(X) - f["mean"]) / f["std"]) @ f["W"].T + f["b"]).numpy())
    ref = m0[[f"prob_{m}" for m in h["materials"]]].to_numpy()
    rows.append(dict(item="Table 13 (BEATs onset L4, fold 0)", level=3, n_samples=len(mrows), max_abs_err=float(np.abs(p - ref).max()),
                     metric_paper="released float16 class probabilities", metric_replay="re-extracted feature + released head",
                     status="ok" if np.abs(p - ref).max() < 5e-3 and (p.argmax(1) == ref.argmax(1)).all() else "check",
                     note=f"argmax agreement {(p.argmax(1) == ref.argmax(1)).mean():.3f}"))



def tactile_part():
    from touch_probe.s2_common import FrameDataset, v_inmain
    from touch_probe.encoders_pixel import PixelEncoder
    from touch_probe import projection as PJ
    MT = os.path.join(R, "manifests/audio_tactile/rct")
    index = pd.read_parquet(os.path.join(MT, "frame_index.parquet"))
    for c in ("frame_path", "background_path", "km2_frame_path"):
        index[c] = [os.path.join(DATA, p) for p in index[c]]
    cfg = "pixel32gray__inmain__raw__Llast"
    pred = pd.read_parquet(f"{R}/predictions/audio_tactile/tactile/{cfg}/partition0/contrastive_projection/pred_seq.parquet")
    p0 = pred[pred.fold == 0]
    mats = sorted({a.split("/")[0] for a in p0.a_id})[:4]
    sel = []
    for m in mats:
        sel += sorted({a for a in p0.a_id if a.startswith(m + "/")} | {b for b in p0.b_id if b.startswith(m + "/")})[:4]
    sub = p0[p0.a_id.isin(sel) & p0.b_id.isin(sel)].reset_index(drop=True)
    fr = index[index.sequence_id.isin(sel) & index.uniform5 & index.usable_pair]
    ds = FrameDataset(fr, {"inmain": v_inmain()})
    enc = PixelEncoder()
    X = np.stack([enc(ds[i][0]["inmain"][None])["raw"][0].numpy() for i in range(len(ds))]).astype(np.float32)
    xf = torch.load(f"{R}/readouts/audio_tactile/tactile/{cfg}/partition0/contrastive_projection/xform_fold0.pt", map_location="cpu", weights_only=False)
    W = torch.load(f"{R}/readouts/audio_tactile/tactile/{cfg}/partition0/contrastive_projection/W_fold0.pt", map_location="cpu", weights_only=False)
    Z = ((torch.from_numpy(X).double() - xf["mean"].double()) @ xf["components"].double()).float().numpy()
    feats = np.zeros((len(index), Z.shape[1]), dtype=np.float32); feats[fr.feat_row.to_numpy()] = Z
    out = PJ.pair_sims(W["weight"], feats, index, sub[["a_id", "b_id", "label", "fold"]], "seq")
    err = np.abs(out.sim.to_numpy(np.float64) - sub.sim.to_numpy(np.float64))
    rows.append(dict(item="Tables 4/11 (pixel baseline, projection, partition 0 fold 0)", level=3, n_samples=len(sel), max_abs_err=float(err.max()),
                     metric_paper="released pair scores", metric_replay="re-extracted pixel features + released PCA + W",
                     status="ok" if err.max() < 1e-4 else "check", note=f"{len(sub)} test pairs among {len(sel)} presses ({len(fr)} frames)"))



def tactile_sparsh_part():
    """SPARSH-MAE ViT-B (best tactile row): 16 test presses -> released extraction code -> released projection W.
    Needs OUTPUT_ROOT/tactile/work/{weights,third_party} laid out as in RUN_COMMANDS.md (Sparsh code + weights)."""
    sys.path.insert(0, os.path.join(R, "code/audio_tactile/tactile/engine"))
    sys.path.insert(0, os.path.join(os.environ["OUTPUT_ROOT"], "tactile/work/third_party/sparsh"))
    import extract as EXT
    from touch_probe.features import InMainDataset, set_fp32
    from touch_probe import projection as PJ
    set_fp32()
    MT = os.path.join(R, "manifests/audio_tactile/rct")
    index = pd.read_parquet(os.path.join(MT, "frame_index.parquet"))
    for c in ("frame_path", "background_path", "km2_frame_path"):
        index[c] = [os.path.join(DATA, p) for p in index[c]]
    cfg = "sparsh-mae-base__inmain__patch_mean__L12"
    pred = pd.read_parquet(f"{R}/predictions/audio_tactile/tactile/{cfg}/partition0/contrastive_projection/pred_seq.parquet")
    p0 = pred[pred.fold == 0]
    mats = sorted({a.split("/")[0] for a in p0.a_id})[:4]
    sel = []
    for m in mats:
        sel += sorted({a for a in p0.a_id if a.startswith(m + "/")} | {b for b in p0.b_id if b.startswith(m + "/")})[:4]
    sub = p0[p0.a_id.isin(sel) & p0.b_id.isin(sel)].reset_index(drop=True)
    fr = index[index.sequence_id.isin(sel) & index.uniform5 & index.usable_pair]
    hk = EXT.Hooked("sparsh-mae-base", EXT.load_model("sparsh-mae-base")).eval()
    ds = InMainDataset(fr)
    X = np.stack([hk(ds[i][0][None])[("patch_mean", 12)][0].float().numpy() for i in range(len(ds))]).astype(np.float32)
    W = torch.load(f"{R}/readouts/audio_tactile/tactile/{cfg}/partition0/contrastive_projection/W_fold0.pt", map_location="cpu", weights_only=False)
    feats = np.zeros((len(index), X.shape[1]), dtype=np.float32); feats[fr.feat_row.to_numpy()] = X
    out = PJ.pair_sims(W["weight"], feats, index, sub[["a_id", "b_id", "label", "fold"]], "seq")
    err = np.abs(out.sim.to_numpy(np.float64) - sub.sim.to_numpy(np.float64))
    rows.append(dict(item="Tables 4/11 (SPARSH-MAE ViT-B, projection, partition 0 fold 0)", level=3, n_samples=len(sel), max_abs_err=float(err.max()),
                     metric_paper="released pair scores", metric_replay="re-extracted SPARSH-MAE features (CPU) + released W",
                     status="ok" if err.max() < 1e-3 else "check", note=f"{len(sub)} test pairs among {len(sel)} presses ({len(fr)} frames)"))


{"audio": audio_part, "tactile": tactile_part, "tactile_sparsh": tactile_sparsh_part}[PART]()
df = pd.DataFrame(rows); print(df.to_string())
p = os.path.join(HERE, "replay_errors.csv")
old = pd.read_csv(p)
key = {"audio": "Table 1", "tactile": "Tables 4/11 (pixel", "tactile_sparsh": "Tables 4/11 (SPARSH"}[PART]
old = old[~((old.level == 3) & old["item"].str.startswith(key))]
pd.concat([old, df]).to_csv(p, index=False)
