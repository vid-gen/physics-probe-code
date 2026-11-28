#!/usr/bin/env python3
"""video-encoder IntPhys wrapper for the FROZEN IntPhys v3 readout (readout_v3, code_version v3:02a5f6c2...).

Derived from release_generative_models/runs/earlier runner/py/run_v3_w2.py (same parser, RunConfig, lock, completion check,
exit codes: 0 done, 75 = budget/signal -> rerun to resume, 1 = error). Differences, none touching a computed number:
  1. Frozen-source validation: aggregate sha1 of readout_v3/*.py must equal FROZEN_V3 (as runner runner_common).
  2. Paths: frozen output_path() only accepts <root>/diffusion_encoder/results/intphys_v3/...; we pass a private
     pseudo-root VROOT=exp_intphys/vroot (C5 shared pixel baseline is cached there too) and give manifest, splits,
     frames and the feature directory explicitly (real ROOT data, features_venc/intphys/<ckpt>/main).
     <out>/feature_cache (resident row cache, ~1x feature size) is a symlink into features_venc/intphys/<ckpt>/
     so it is deleted together with the features after cleanup.
  3. Head weights (protocol §3): every outer refit (refit_probes_batched) is intercepted after it returns; each
     FittedProbe.state_dict() (fold preprocessor mean/scale/PCA, logistic beta or MLP/attention state_dict,
     epochs, config) is saved to <out>/head_weights/<dataset>/<control>/<head>_seed<s>_<split>_fold<f>_<key>.pt
     with the outer-fold identity and the selected candidate (layer/pool/hparams); index in head_weights/index.jsonl.
     Probes, RNG and the call order are untouched. With EI_VERIFY_WEIGHTS=1 each saved file is reloaded into a fresh
     FittedProbe and must reproduce the original probe's logits on 8 training rows (max |diff| logged).
  4. No surprise guard / lazy store (V-JEPA-style rows have no surprise array; frozen code handles that).
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.path.insert(0, str(C.SRC))
sys.path.insert(0, str(C.T09))


def frozen_version():
    digest = hashlib.sha1()
    for path in sorted(C.SRC_V3.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    version = "v3:" + digest.hexdigest()
    if C.FROZEN_V3 and version != C.FROZEN_V3:
        raise RuntimeError(f"readout_v3 sources differ from frozen {C.FROZEN_V3}: {version}")
    return version


class WeightSaver:
    def __init__(self, pipeline, batched, output, verify=False):
        self.pipeline, self.batched, self.root = pipeline, batched, Path(output) / "head_weights"
        self.verify = verify
        self.identity = None
        self.candidates = {}
        self.count = 0
        self.max_verify_diff = 0.0
        self.root.mkdir(parents=True, exist_ok=True)
        R = pipeline.ReadoutRunner
        self._orig_outer, self._orig_cfg = R._outer_fold, R.train_config
        self._orig_refit = batched.refit_probes_batched
        sig = inspect.signature(R._outer_fold)
        saver = self

        def outer(runner, *args, **kwargs):
            bound = sig.bind(runner, *args, **kwargs)
            bound.apply_defaults()
            b = bound.arguments
            saver.identity = {k: b[k] for k in ("dataset", "seed", "head", "control", "fold", "split_name", "fixed_sigma")}
            saver.identity["row"] = runner.config.row
            saver.candidates = {}
            try:
                return saver._orig_outer(runner, *args, **kwargs)
            finally:
                saver.identity = None

        def train_config(runner, candidate):
            cfg = saver._orig_cfg(runner, candidate)
            saver.candidates[id(cfg)] = (cfg, candidate.to_dict(), candidate.key)
            return cfg

        def refit(jobs, *, device="cuda", max_jobs=4):
            jobs = list(jobs)
            probes = saver._orig_refit(jobs, device=device, max_jobs=max_jobs)
            if saver.identity is not None:
                saver.save(jobs, probes)
            return probes

        R._outer_fold, R.train_config = outer, train_config
        batched.refit_probes_batched = refit

    def save(self, jobs, probes):
        import torch
        ident = self.identity
        for job, probe in zip(jobs, probes):
            _, cand, key = self.candidates.get(id(job["config"]), (None, None, None))
            khash = hashlib.sha1((key or "unknown").encode()).hexdigest()[:8]
            d = self.root / str(ident["dataset"]) / str(ident["control"])
            name = f"{ident['head']}_seed{ident['seed']}_{str(ident['split_name']).replace('/', '-')}_fold{ident['fold']}_{khash}.pt"
            sd = probe.state_dict()
            sd["config"] = dataclasses.asdict(sd["config"])
            sd["config"].pop("deadline_monotonic", None)
            payload = {"identity": ident, "candidate": cand, "candidate_key": key, "refit_seed": job.get("seed"),
                       "refit_epochs": job.get("epochs"), "pca": job.get("pca"), "n_train": len(job["y_train"]),
                       "probe": sd, "code_version": C.FROZEN_V3}
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / (name + ".tmp")
            torch.save(payload, tmp)
            os.replace(tmp, d / name)
            rec = {**{k: v for k, v in ident.items()}, "candidate": cand, "file": str((d / name).relative_to(self.root))}
            if self.verify:
                rec["verify_max_abs_diff"] = self._verify(d / name, probe, job)
            with (self.root / "index.jsonl").open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            self.count += 1

    def _verify(self, path, probe, job):
        import numpy as np
        import torch
        from mass_probe.intphys.readout_v3.heads import HeadConfig, make_head
        from mass_probe.intphys.readout_v3.preprocess import FoldPreprocessor
        from mass_probe.intphys.readout_v3.training import FittedProbe, TrainConfig
        payload = torch.load(path, map_location="cpu", weights_only=False)
        sd = payload["probe"]
        cfgd = dict(sd["config"])
        head = HeadConfig(**cfgd.pop("head"))
        cfg = TrainConfig(head=head, **cfgd)
        prep = FoldPreprocessor()
        ps = sd["preprocessor"]
        dev = probe.device
        prep.device = dev
        prep.deadline_monotonic = None
        for k in ("mean", "scale", "components", "pca_mean"):
            setattr(prep, k, None if ps[k] is None else ps[k].to(dev))
        for k in ("input_dim", "output_dim", "pca_solver", "spatial_mean", "temporal_mean"):
            setattr(prep, k, ps[k])
        if sd["beta"] is not None:
            clone = FittedProbe(prep, cfg, dev, beta=sd["beta"].to(dev))
        else:
            model = make_head(prep.output_dim, head, time_steps=sd["time_steps"]).to(dev)
            model.load_state_dict(sd["model"])
            clone = FittedProbe(prep, cfg, dev, model=model)
        x = job["x_train"]
        from mass_probe.intphys.readout_v3.data import IndexedFeatures
        idx = np.arange(min(8, len(job["y_train"])))
        xs = IndexedFeatures(x.source, x.indices[idx]) if isinstance(x, IndexedFeatures) else x[:8]
        a = np.asarray(probe.predict(xs), dtype=np.float64)
        b = np.asarray(clone.predict(xs), dtype=np.float64)
        diff = float(np.max(np.abs(a - b)))
        self.max_verify_diff = max(self.max_verify_diff, diff)
        return diff


def link_feature_cache(output, ckpt, feat_root):
    """<out>/feature_cache -> features_venc/intphys/<ckpt>/readout_cache (big resident cache lives with features)."""
    target = Path(feat_root) / ckpt / "readout_cache"
    target.mkdir(parents=True, exist_ok=True)
    link = Path(output) / "feature_cache"
    if link.is_symlink():
        if Path(os.readlink(link)) != target:
            raise RuntimeError(f"{link} points elsewhere")
        return
    if link.exists():
        raise RuntimeError(f"{link} exists and is not our symlink")
    link.symlink_to(target)


def main():
    version = frozen_version()
    import mass_probe.intphys.readout_v3.pipeline as pipeline
    if os.environ.get("C_FIT_PEAK_GB"):
        import mass_probe.intphys.readout_v3.fit_memory as FM
        FM.FIT_PEAK_BYTES = int(float(os.environ["C_FIT_PEAK_GB"]) * FM.GIB)
    if os.environ.get("C_LAZY_STORE") == "1":
        os.environ.setdefault("LAZY_STORE_CACHE_ROOT", str(C.FEAT_ROOT / "_lazy_cache"))
        sys.path.insert(0, str(HERE))
        import lazy_store
        import mass_probe.intphys.readout_v3.resident as resident
        pipeline.ResidentFeatureStore = lazy_store.make_lazy_store(resident)
    import mass_probe.intphys.readout_v3.batched as batched
    from mass_probe.intphys.readout_v3.pipeline import DEFAULT_CONTROLS, DEFAULT_HEADS, RunConfig, run_readout, output_path
    from runner_common import completed
    if pipeline.code_version() != version:
        raise RuntimeError("imported source identity differs from frozen source")

    p = argparse.ArgumentParser()
    p.add_argument("--row", required=True, help="ckpt_id")
    p.add_argument("--device", default="cuda")
    p.add_argument("--budget-seconds", type=float, default=5400.)
    p.add_argument("--heads", nargs="+", choices=DEFAULT_HEADS, default=DEFAULT_HEADS)
    p.add_argument("--controls", nargs="*", choices=DEFAULT_CONTROLS, default=DEFAULT_CONTROLS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--inner-seeds", nargs="+", type=int, default=[0])
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--no-sigma-diagnostics", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--feat-root", default=str(C.FEAT_ROOT))
    p.add_argument("--features-directory")
    p.add_argument("--output-directory", help="must be inside VROOT/diffusion_encoder/results/intphys_v3")
    p.add_argument("--manifest-path", default=str(C.MANIFEST))
    p.add_argument("--splits-path", default=str(C.SPLITS))
    p.add_argument("--frames-directory", default=str(C.FRAMES))
    p.add_argument("--require-done-marker", action="store_true", help="refuse unless EXTRACT_DONE.json exists")
    a = p.parse_args()
    if a.budget_seconds <= 0 or a.n_boot < 0 or a.max_epochs < 1 or a.patience < 1:
        p.error("invalid budget, bootstrap count or training epochs")
    if len(a.inner_seeds) != 1:
        p.error("§14 requires exactly one inner initialization seed")
    if a.require_done_marker and not C.done_marker(a.row, a.feat_root).exists():
        print(f"no {C.done_marker(a.row, a.feat_root)}; features incomplete", file=sys.stderr)
        return 1
    features = a.features_directory or str(C.feat_dir(a.row, a.feat_root))
    config = RunConfig(root=str(C.VROOT), row=a.row, device=a.device, budget_seconds=a.budget_seconds,
                       heads=tuple(a.heads), controls=tuple(a.controls), seeds=tuple(a.seeds),
                       inner_seeds=tuple(a.inner_seeds), max_epochs=a.max_epochs, patience=a.patience,
                       n_boot=a.n_boot, sigma_diagnostics=not a.no_sigma_diagnostics,
                       require_ready=True, resume=not a.no_resume,
                       manifest_path=a.manifest_path, splits_path=a.splits_path,
                       features_directory=features, output_directory=a.output_directory,
                       frames_directory=a.frames_directory, debug_only=False, r0_global_screen_only=False)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    output = output_path(config)
    output.mkdir(parents=True, exist_ok=True)
    link_feature_cache(output, a.row, a.feat_root)
    lock = (output / "execution.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("row already running; refusing duplicate", file=sys.stderr)
        return 3
    if completed(C.T09, a.row, version, output=output):
        print("matching frozen complete metrics; skipping completed row")
        return 0
    if os.environ.get("EI_NO_WEIGHTS") == "1":
        saver = type("NoSaver", (), {"count": 0, "max_verify_diff": None})()
    else:
        saver = WeightSaver(pipeline, batched, output, verify=os.environ.get("EI_VERIFY_WEIGHTS") == "1")
    started, started_unix = time.monotonic(), time.time()
    outcome, telemetry, result = "incomplete", {}, {}
    import signal

    def stop(signum, _frame):
        raise TimeoutError(f"signal {signum}; resume from completed checkpoints")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    try:
        import torch
        torch.set_num_threads(4)
        if config.device.startswith("cuda"):
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats()
            telemetry["device_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
        result = run_readout(config)
        outcome = result["status"]
        if outcome not in ("complete", "diagnostic_complete"):
            raise TimeoutError(f"readout status {outcome}; resume required")
        if outcome == "complete" and not completed(C.T09, a.row, version, output=output):
            raise RuntimeError("completion failed frozen-version/full-protocol validation")
    except (TimeoutError, BlockingIOError) as error:
        print(json.dumps({"status": "incomplete", "reason": str(error), "resume": True}), file=sys.stderr)
        return 75
    except Exception as error:
        traceback.print_exc()
        print(json.dumps({"status": "incomplete", "error_type": type(error).__name__, "reason": str(error)}),
              file=sys.stderr)
        return 1
    finally:
        try:
            import torch
            if torch.cuda.is_initialized():
                telemetry.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved())
        except Exception:
            pass
        try:
            import resource
            telemetry["max_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        except Exception:
            pass
        with (output / "attempts.jsonl").open("a") as stream:
            stream.write(json.dumps({"pid": os.getpid(), "started_unix": started_unix, "finished_unix": time.time(),
                                     "row": a.row, "code_version": version, "wrapper": "release copy of run_readout_v3.py", "lazy_store": os.environ.get("C_LAZY_STORE") == "1", "fit_peak_gb": os.environ.get("C_FIT_PEAK_GB"),
                                     "head_weight_files": saver.count, "verify_max_abs_diff": saver.max_verify_diff,
                                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), **telemetry,
                                     "elapsed_seconds": time.monotonic() - started, "status": outcome}) + "\n")
    print(json.dumps({"status": result.get("status"), "row": a.row, "elapsed_seconds": result.get("elapsed_seconds"),
                      "head_weight_files": saver.count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
