"""Complete, resumable nested CV; completion is published only after controls."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections import OrderedDict
import gc
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .controls import center_quad_predictions, shuffle_quad_labels
from .cv import (Candidate, candidate_grid, frozen_folds, inner_folds,
                 screening_grid, refinement_grid, inherited_candidate, dataset_identity_folds)
from .data import IndexedFeatures, PixelFeatureStore, load_protocol
from .resident import ResidentFeatureStore
from .metrics import METRICS, evaluate_predictions, youden_threshold


DEFAULT_HEADS = ("R0", "R1", "R2-LSE", "R2-topk", "R2b", "R3")
DEFAULT_CONTROLS = ("C1", "C2", "C3", "C4_front", "C4_back", "C8", "C9", "LOCO", "C5")


@dataclass
class RunConfig:
    root: str = os.environ.get("OUTPUT_ROOT", ".")
    row: str = ""
    device: str = "cuda"
    budget_seconds: float = 1800.
    heads: tuple = DEFAULT_HEADS
    controls: tuple = DEFAULT_CONTROLS
    seeds: tuple = (0, 1, 2)
    inner_seeds: tuple = (0,)
    max_epochs: int = 200
    patience: int = 20
    n_boot: int = 2000
    sigma_diagnostics: bool = True
    require_ready: bool = True
    resume: bool = True
    manifest_path: str | None = None
    splits_path: str | None = None
    features_directory: str | None = None
    output_directory: str | None = None
    frames_directory: str | None = None
    debug_only: bool = False
    r0_global_screen_only: bool = False


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_default, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=_json_default).encode()).hexdigest()


def _source_identity_at_import():
    """Snapshot metadata before a worker waits for memory admission."""
    digest = hashlib.sha1()
    implementation = {}
    directory = Path(__file__).parent
    for source in sorted(directory.glob("*.py")):
        contents = source.read_bytes()
        digest.update(source.name.encode() + b"\0" + contents + b"\0")
        implementation[source.name] = hashlib.sha256(contents).hexdigest()
    return "v3:" + digest.hexdigest(), implementation


_IMPORTED_CODE_VERSION, _IMPORTED_IMPLEMENTATION_SHA256 = _source_identity_at_import()


def code_version():
    """Return the source identity captured when this module was imported."""
    return _IMPORTED_CODE_VERSION


def output_path(config):
    root = Path(config.root).resolve()
    target = Path(config.output_directory or root / "diffusion_encoder/results/intphys_v3" / config.row).resolve()
    permitted = (root / "diffusion_encoder/results/intphys_v3", root / "diffusion_encoder/logs/intphys/T09")
    if not any(target.is_relative_to(base) for base in permitted):
        raise ValueError("v3 output must be inside results/intphys_v3 or logs/intphys/T09")
    return target


class ReadoutRunner:
    def __init__(self, config: RunConfig):
        if len(config.inner_seeds) != 1:
            raise ValueError("§14 selection requires exactly one inner initialization seed")
        if str(config.device).startswith("cuda"):
            import torch
            torch.set_float32_matmul_precision("high")
        self.config = config
        self.root = Path(config.root)
        self.output = output_path(config)
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.deadline = self.started + config.budget_seconds
        manifest_path = config.manifest_path or self.root / "data/manifests/intphys_manifest_v1.csv"
        splits_path = config.splits_path or self.root / "data/manifests/intphys_splits_v1.json"
        self.manifest, self.splits, self.protocol = load_protocol(
            manifest_path, splits_path, require_ready=config.require_ready)
        self.training = self.manifest[self.manifest.in_train].reset_index(drop=True)
        self.debug = self.manifest[self.manifest.subset.str.casefold() == "debug"].reset_index(drop=True)
        feature_directory = Path(config.features_directory or self.root / "features/intphys" / config.row / "main")
        debug_present = self.debug.clip_id.map(lambda clip: (feature_directory / f"{clip}.npz").exists()).astype(bool)
        self.store = ResidentFeatureStore(feature_directory, self.training.clip_id, device=config.device,
                                          deadline_monotonic=self.deadline,
                                          extra_clip_ids=self.debug.loc[debug_present, "clip_id"],
                                          cache_directory=self.output / "feature_cache", workers=4)
        self.debug_available = self.debug[debug_present].reset_index(drop=True)
        self.debug_missing = self.debug.loc[~debug_present, "clip_id"].tolist()
        self.code_version = code_version()
        self.protocol["code_version"] = self.code_version
        self.protocol["outer_epoch_policy"] = "full outer-training fixed epochs = ceil(median inner best epochs); no outer holdout; R0 full training"
        self.protocol["feature_meta"] = self.store.meta
        self.protocol["neural_matmul_precision"] = "high" if str(config.device).startswith("cuda") else "highest"
        feature_stats = []
        for clip in self.training.clip_id:
            source = self.store.directory / f"{clip}.npz"
            stat = source.stat()
            feature_stats.append((clip, stat.st_size, stat.st_mtime_ns))
        self.protocol["training_feature_stat_sha256"] = _digest(feature_stats)
        self.protocol["implementation_sha256"] = {
            name: _IMPORTED_IMPLEMENTATION_SHA256[name]
            for name in ("data.py", "cv.py", "controls.py", "pipeline.py", "heads.py", "training.py", "preprocess.py", "metrics.py", "resident.py", "batched.py", "fit_memory.py")}
        settings = asdict(config)
        for key in ("budget_seconds", "resume", "output_directory", "debug_only"):
            settings.pop(key)
        self.signature = _digest({"config": settings, "protocol": self.protocol})
        self.checkpoints = self.output / "checkpoints" / self.signature[:16]
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self._written_checkpoints = set()
        self._inner_results = OrderedDict()
        self._inner_result_bytes = 0
        self._selection_metadata = {}
        self._inner_fold_cache = {}
        self.selected = []
        self.c5_cache_provenance = None
        self.attention_paths = []
        self.debug_rows = []
        self._thermal_initialized = False
        self._hot_uuid = None
        self._thermal_checked = 0.
        self._cooldowns = []
        self.progress = {"code_version": self.code_version, "status": "running", "row": config.row, "signature": self.signature,
                         "protocol": self.protocol, "invocation_budget_seconds": config.budget_seconds,
                         "inner_initialization_seeds": list(config.inner_seeds),
                         "outer_split_seeds": list(config.seeds), "stage": "initialization",
                         "performance": self._performance_stats(),
                         "resident_features": dict(self.store.timings)}
        counts = self.estimate_fit_counts()
        atomic_json(self.output / ("debug_run_protocol.json" if config.debug_only else "run_protocol.json"), {**self.progress, "config": asdict(config),
                    "candidate_counts_per_head": {
                        "R0_screen": len(screening_grid(self.store, global_only=config.r0_global_screen_only)),
                        "R2-LSE_refinement": 4 * min(3, len(screening_grid(self.store))),
                        **{h: (5 if h == "R0" else 1) for h in config.heads}},
                    "estimated_fit_counts": counts,
                    "selection_policy": "§14 training-only R0 C=1 screen all combinations, top3 × four R2-LSE settings; mean 4-fold AUC, deterministic grid-order ties; R0 final five-C selection; other heads inherit one configuration",
                    "control_policy": "R2-LSE seed0 only; ordinary controls freeze same-fold Main selection; C9/LOCO select independently inside their own outer training set; C5 selects only its own mode",
                    "PCA_policy": "D>=2048 fixed training-fold PCA256 primary; R2-LSE selected configuration also reported without PCA",
                    "H3_policy": "R2-LSE only, freeze selected layer/pool/hidden/dropout and evaluate each sigma with training-only inner calibration",
                    "r0_global_screen_only": config.r0_global_screen_only,
                    "r0_screen_fallback_policy": "Explicit alternate signature only after measured cumulative runtime >2700s; global top3 grid4 supplemented then final top3 refined",
                    "warning": "Budget expiry preserves checkpoints; completion requires all planned fits and controls",
                    "main_protocol": "IntPhys2 Main supervised decodability; not official zero-shot leaderboard",
                    "C3_semantics": "permute raw feature sequence; R2 recalculates delta after permutation; R3 uses temporal position encoding"})
        print(json.dumps({"row": config.row, "budget_seconds": config.budget_seconds,
                          "estimated_inner_fits": counts["total_inner_fits"],
                          "warning": "Debug-only uses frozen selections without inner search" if config.debug_only else
                          "Two-stage training-only selection; timeout preserves checkpoints without publishing metrics.json"}), flush=True)

    def estimate_fit_counts(self):
        """Count the complete planned search before any fitting, including controls."""
        if self.config.debug_only:
            return {"total_inner_fits": 0, "main_inner_fits": 0,
                    "notes": "Debug-only refits frozen outer models; no inner candidate search"}
        split_dict = self.splits.get("splits", self.splits)
        combinations = len(screening_grid(self.store, global_only=self.config.r0_global_screen_only))
        supplemental = min(3, combinations) if self.config.r0_global_screen_only and hasattr(self.store, "shape_grid") else 0
        shortlist = min(3, combinations + supplemental)
        selection_candidates = combinations + supplemental + 4 * shortlist
        head_calibration = sum(4 if h == "R0" else 0 if h == "R2-LSE" else 1
                               for h in self.config.heads)
        diagnostic = ((len(self.store.sigmas) - 1 if self.config.sigma_diagnostics else 0)
                      + int(self.store.dimension >= 2048)) if "R2-LSE" in self.config.heads else 0
        counts, refits = {}, {}
        for dataset in sorted(self.training.dataset.unique()):
            outer = sum(len(split_dict[f"{dataset}/sgkf5_seed{s}"]) for s in self.config.seeds)
            seed0_outer = len(split_dict[f"{dataset}/sgkf5_seed0"])
            dataset_counts = {"main": outer * (selection_candidates + head_calibration + diagnostic) * 4}
            dataset_refits = {"main": outer * (len(self.config.heads) + diagnostic)}
            for control in self.config.controls:
                if control in {"C1", "C2", "C3", "C4_front", "C4_back"}:
                    dataset_counts[control] = seed0_outer * 4
                    dataset_refits[control] = seed0_outer
                elif control == "C8":
                    dataset_counts[control] = dataset_refits[control] = 0
                elif control == "C9" and dataset == "intphys2":
                    n = len(split_dict[f"{dataset}/template5"])
                    dataset_counts[control] = n * selection_candidates * 4
                    dataset_refits[control] = n
                elif control == "LOCO":
                    n = sum(len(v) for k, v in split_dict.items() if k.startswith(f"{dataset}/loco_"))
                    dataset_counts[control] = n * selection_candidates * 4
                    dataset_refits[control] = n
                elif control == "C5":
                    dataset_counts[control] = seed0_outer * 2 * 4 * 4
                    dataset_refits[control] = seed0_outer * 2
            counts[dataset], refits[dataset] = dataset_counts, dataset_refits
        identity_fits = 5 * selection_candidates * 4
        return {"per_dataset": counts, "outer_refits_per_dataset": refits,
                "dataset_identity_inner_fits": identity_fits, "dataset_identity_outer_refits": 5,
                "total_inner_fits": sum(sum(v.values()) for v in counts.values()) + identity_fits,
                "main_inner_fits": sum(v["main"] for v in counts.values()),
                "total_outer_refits": sum(sum(v.values()) for v in refits.values()) + 5,
                "screen_candidates_per_outer_train": combinations + supplemental,
                "refinement_candidates_per_outer_train": 4 * shortlist,
                "notes": "Exact cold-run fit count: four inner folds/one initialization; R0 C=1 reused from screen, four additional final C fits; sigma-selected calibration reused; C5 cache may avoid its fits; bootstrap/Debug deferred refits excluded"}

    def check_budget(self, stage):
        self.progress["stage"] = stage
        if time.monotonic() >= self.deadline:
            raise TimeoutError(f"budget exhausted at {stage}")
        self._check_hot_gpu()

    def _check_hot_gpu(self):
        """Honor the known local hot-card policy; check at most every 10 seconds."""
        if not str(self.config.device).startswith("cuda"):
            return
        if not self._thermal_initialized:
            import torch
            identifier = str(getattr(torch.cuda.get_device_properties(self.config.device), "uuid", ""))
            if "fd07b27e" in identifier.casefold():
                self._hot_uuid = identifier if identifier.startswith("GPU-") else "GPU-" + identifier
            self._thermal_initialized = True
        if not self._hot_uuid or time.monotonic() - self._thermal_checked < 10:
            return
        while True:
            self._thermal_checked = time.monotonic()
            try:
                result = subprocess.run(["nvidia-smi", "--id=" + self._hot_uuid,
                                         "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, timeout=5, check=True)
                temperature = float(result.stdout.strip().splitlines()[0])
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.progress["thermal_monitor_error"] = str(error)
                return
            if temperature < float(os.environ.get("THERMAL_PAUSE_C", "85")):
                return
            self._cooldowns.append({"unix_time": time.time(), "gpu_uuid": self._hot_uuid,
                                    "temperature_celsius": temperature, "requested_sleep_seconds": 60})
            atomic_json(self.output / "thermal_cooldowns.json", {"records": self._cooldowns})
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("budget exhausted during hot-GPU cooldown")
            time.sleep(min(60., remaining))

    def _checkpoint(self, kind, identifier):
        return self.checkpoints / kind / (_digest(identifier) + ".json")

    def _load_checkpoint(self, path):
        if (self.config.resume or path in self._written_checkpoints) and path.exists():
            return json.loads(path.read_text())
        return None

    def _remember_inner_result(self, path, result):
        size = result["oof"].nbytes + 2048
        if not hasattr(self, "_inner_results"):
            self._inner_results, self._inner_result_bytes = OrderedDict(), 0
        if path in self._inner_results:
            _, old_size = self._inner_results.pop(path)
            self._inner_result_bytes -= old_size
        self._inner_results[path] = (result, size)
        self._inner_result_bytes += size
        while self._inner_result_bytes > 64 * 1024 * 1024:
            _, (_, old_size) = self._inner_results.popitem(last=False)
            self._inner_result_bytes -= old_size

    def _performance_stats(self):
        if not hasattr(self, "performance"):
            self.performance = {key: 0 for key in (
                "inner_fit_calls", "inner_fits", "inner_fit_seconds", "outer_refit_calls", "outer_refits", "outer_refit_seconds",
                "inner_scoring_seconds", "cached_score_vectors", "fallback_score_vectors",
                "cached_scoring_seconds", "fallback_scoring_seconds", "inherited_precalibration_stages",
                "checkpoint_writes", "checkpoint_write_seconds", "completed_inner_cache_hits",
                "compiled_execution_batches", "compiled_cold_seconds", "compiled_calls", "compiled_cold_calls",
                "compiled_fallback_calls", "precomputed_execution_batches", "unidentified_execution_probe_reports")}
        return self.performance

    def _write_checkpoint(self, path, value):
        started = time.monotonic()
        atomic_json(path, value)
        stats = self._performance_stats()
        stats["checkpoint_writes"] += 1
        stats["checkpoint_write_seconds"] += time.monotonic() - started
        self._written_checkpoints.add(path)

    def _record_execution_reports(self, probes):
        stats, seen = self._performance_stats(), set()
        for probe in probes:
            info = getattr(probe, "cache_info", {})
            execution = info.get("batch_execution_id")
            if execution is None:
                stats["unidentified_execution_probe_reports"] += 1
                continue
            if execution in seen:
                continue
            seen.add(execution)
            if info.get("precomputed_head_input", {}).get("enabled"):
                stats["precomputed_execution_batches"] += 1
            compiled = info.get("compiled_step", {})
            if compiled.get("enabled"):
                stats["compiled_execution_batches"] += 1
                stats["compiled_cold_seconds"] += compiled.get("cold_seconds", 0.)
                for key in ("calls", "cold_calls", "fallback_calls"):
                    stats[f"compiled_{key}"] += compiled.get(key, 0)
    def _folds_for_identity(self, frame, identity, group_column="group_key"):
        key = tuple(identity[k] for k in ("dataset", "seed", "fold", "split", "training_sha256")) + (group_column,)
        if not hasattr(self, "_inner_fold_cache"):
            self._inner_fold_cache = {}
        if key not in self._inner_fold_cache:
            self._inner_fold_cache[key] = inner_folds(
                frame, seed=identity["seed"] * 100 + identity["fold"], group_column=group_column)
        return self._inner_fold_cache[key]

    @staticmethod
    def _inner_scores(probe, job, which):
        scores = getattr(probe, f"inner_{which}_scores", None)
        if scores is None:
            scores = probe.predict(job["x_val" if which == "valid" else "x_train"])
        scores = np.asarray(scores, dtype=float)
        expected = len(job["y_val" if which == "valid" else "y_train"])
        if scores.shape != (expected,) or not np.isfinite(scores).all():
            raise ValueError(f"invalid cached inner {which} logits")
        return scores

    def train_config(self, candidate):
        from .heads import HeadConfig
        from .training import TrainConfig
        name = "R2" if candidate.head in {"R2-LSE", "R2-topk"} else candidate.head
        head = HeadConfig(name=name, hidden_dim=candidate.hidden_dim, dropout=candidate.dropout,
                          pooling="topk" if candidate.head == "R2-topk" else "lse", l2_C=candidate.l2_C)
        kwargs = dict(head=head, max_epochs=self.config.max_epochs, patience=self.config.patience)
        if "deadline_monotonic" in TrainConfig.__dataclass_fields__:
            kwargs["deadline_monotonic"] = self.deadline
        return TrainConfig(**kwargs)

    @staticmethod
    def _load_features(store, clip_ids, candidate, control, seed):
        loader = (store.load_r0_slice if candidate.head == "R0" and hasattr(store, "load_r0_slice")
                  else store.load_slice)
        feature_control = "main" if control == "dataset_identity" else control
        return loader(clip_ids, candidate.layer, candidate.sigma, candidate.pool, feature_control, seed)

    @staticmethod
    def _inner_identity(identity, frame, control):
        return {k: identity[k] for k in ("dataset", "seed", "fold", "split")} | {
            "control": control,
            "training_sha256": _digest(frame[["clip_id", "label", "group_key"]].to_dict("records"))}

    def _select(self, frame, folds, store, identity, control, seed):
        """Select one R2 configuration wholly inside an outer training fold."""
        path = self._checkpoint("selection", identity)
        if not hasattr(self, "_selection_metadata"):
            self._selection_metadata = {}
        saved = self._selection_metadata.get(path)
        if saved is None:
            saved = self._load_checkpoint(path)
        if saved is not None:
            self._selection_metadata[path] = saved
            candidate = Candidate(**saved["winner"])
            return self._candidate_inner(frame, folds, candidate, store, identity, control, seed), saved
        screen = screening_grid(store, global_only=self.config.r0_global_screen_only)
        screening_results = []
        if control.startswith("C5_"):
            shortlist = screen
        else:
            screening_results = self._candidates_inner(frame, folds, screen, store, identity, control, seed)
            ranked = sorted(screening_results, key=lambda result: -result["score"])
            if self.config.r0_global_screen_only and hasattr(store, "shape_grid"):
                supplemental = [replace(result["candidate"], pool="grid4") for result in ranked[:3]]
                screening_results.extend(self._candidates_inner(frame, folds, supplemental, store, identity, control, seed))
                ranked = sorted(screening_results, key=lambda result: -result["score"])
            shortlist = [result["candidate"] for result in ranked[:3]]
        grid = refinement_grid(shortlist)
        winner = None
        for result in self._candidates_inner(frame, folds, grid, store, identity, control, seed):
            if winner is None or result["score"] > winner["score"]:
                winner = result
        if winner is None:
            raise ValueError("empty refinement grid")
        saved = {"identity": identity, "winner": winner["candidate"].to_dict(),
                 "shortlist": [candidate.to_dict() for candidate in shortlist],
                 "screen": [{"candidate": result["candidate"].to_dict(), "auc": result["score"]}
                            for result in screening_results],
                 "screen_candidate_count": len(screening_results), "refinement_candidate_count": len(grid),
                 "training_clip_ids": frame.clip_id.tolist(), "outer_test_labels_used": False,
                 "policy": "training-only four-fold R0 C=1 top3, then four R2 settings per combination",
                 "r0_global_screen_only": self.config.r0_global_screen_only}
        self._write_checkpoint(path, saved)
        self._selection_metadata[path] = saved
        return winner, saved

    def _candidate_inner(self, frame, folds, candidate, store, identity, control, seed):
        return self._candidates_inner(frame, folds, [candidate], store, identity, control, seed)[0]

    def _precalibrate_inherited(self, frame, folds, winner, store, identity, control, seed):
        """Share fold preprocessing across inherited neural heads; each still
        trains its own four-fold batch with exactly the original job seeds.
        R0 keeps its independent logistic batch width and R2-LSE its search.
        """
        if control != "main":
            return
        if not hasattr(self, "_inherited_precalibrated"):
            self._inherited_precalibrated = set()
        key = self._checkpoint("selection", identity)
        if key in self._inherited_precalibrated:
            return
        candidates = [inherited_candidate(winner["candidate"], head) for head in self.config.heads
                      if head in {"R1", "R2-topk", "R2b", "R3"}]
        if candidates:
            self._candidates_inner(frame, folds, candidates, store, identity, control, seed)
            self._performance_stats()["inherited_precalibration_stages"] += 1
        self._inherited_precalibrated.add(key)

    def _candidates_inner(self, frame, folds, candidates, store, identity, control, seed):
        """Batch a whole selection stage while retaining per-candidate resumable OOF."""
        from .batched import fit_probes_batched
        if candidates and all(c.head == "R0" for c in candidates) and hasattr(store, "release_device_for_r0"):
            store.release_device_for_r0()
        if getattr(store, "residency", None) == "layer_sigma" and any(c.head != "R0" for c in candidates):
            groups = {}
            for index, candidate in enumerate(candidates):
                groups.setdefault((candidate.layer, candidate.sigma, candidate.pool, candidate.head == "R0"), []).append((index, candidate))
            if len(groups) > 1:
                ordered = [None] * len(candidates)
                for entries in groups.values():
                    group_results = self._candidates_inner(frame, folds, [c for _, c in entries],
                                                          store, identity, control, seed)
                    for (index, _), result in zip(entries, group_results):
                        ordered[index] = result
                return ordered
        states, jobs, destinations = [], [], []
        feature_slices, fold_slices = {}, {}
        y = frame.label.to_numpy()
        for candidate in candidates:
            cache = self._checkpoint("inner", {"identity": identity, "candidate": candidate.to_dict()})
            cached = getattr(self, "_inner_results", {}).get(cache)
            if cached is not None:
                self._inner_results.move_to_end(cache)
                self._performance_stats()["completed_inner_cache_hits"] += 1
                states.append((candidate, cache, None, cached[0]))
                continue
            saved = self._load_checkpoint(cache) or {"candidate": candidate.to_dict(), "fits": []}
            states.append((candidate, cache, saved, None))
            done = {(f["inner_seed"], f["inner_fold"]) for f in saved["fits"]}
            pending = [(s, i, tr, va) for s in self.config.inner_seeds for i, (tr, va) in enumerate(folds)
                       if (s, i) not in done]
            if not pending:
                continue
            self.check_budget("load resident inner candidate slice")
            feature_key = (candidate.layer, candidate.sigma, candidate.pool, candidate.head == "R0")
            if feature_key not in feature_slices:
                feature_slices[feature_key] = self._load_features(store, frame.clip_id, candidate, control, seed)
            x = feature_slices[feature_key]
            for init_seed, fold, train, valid in pending:
                training_seed = seed * 100000 + int(identity["fold"]) * 1000 + init_seed * 10 + fold
                fold_key = (feature_key, fold)
                if fold_key not in fold_slices:
                    fold_slices[fold_key] = (IndexedFeatures(x, train), IndexedFeatures(x, valid))
                train_x, valid_x = fold_slices[fold_key]
                jobs.append(dict(x_train=train_x, y_train=y[train], x_val=valid_x, y_val=y[valid],
                                 config=self.train_config(candidate), seed=training_seed,
                                 quad_train=frame.iloc[train].quad_id.to_numpy(), pca=candidate.pca))
                destinations.append((saved, cache, init_seed, fold, training_seed, train, valid))
        if jobs:
            self.check_budget(f"batch inner stage {identity}: {len(jobs)} fits")
            batch_size = len(jobs) if all(job["config"].head.name == "R0" for job in jobs) else 4
            fit_started = time.monotonic()
            probes = fit_probes_batched(jobs, device=self.config.device, max_jobs=batch_size)
            stats = self._performance_stats()
            stats["inner_fit_calls"] += 1
            stats["inner_fits"] += len(jobs)
            stats["inner_fit_seconds"] += time.monotonic() - fit_started
            self._record_execution_reports(probes)
            if len(probes) != len(jobs):
                raise AssertionError("batched trainer returned wrong number of probes")
            remaining = {}
            for _, cache, *_ in destinations:
                remaining[cache] = remaining.get(cache, 0) + 1
            for job, probe, destination in zip(jobs, probes, destinations):
                saved, cache, init_seed, fold, training_seed, train, valid = destination
                scoring_started = time.monotonic()
                scores = {}
                for which in ("valid", "train"):
                    kind = "cached" if getattr(probe, f"inner_{which}_scores", None) is not None else "fallback"
                    stats[f"{kind}_score_vectors"] += 1
                    score_started = time.monotonic()
                    scores[which] = self._inner_scores(probe, job, which)
                    stats[f"{kind}_scoring_seconds"] += time.monotonic() - score_started
                logits, train_logits = scores["valid"], scores["train"]
                stats["inner_scoring_seconds"] += time.monotonic() - scoring_started
                saved["fits"].append({"inner_seed": init_seed, "inner_fold": fold,
                    "training_seed": training_seed, "valid_indices": valid.tolist(), "logits": logits.tolist(),
                    "auc": float(roc_auc_score(y[valid], logits)),
                    "train_auc": float(roc_auc_score(y[train], train_logits)),
                    "best_epoch": int(probe.best_epoch), "epochs": int(probe.epochs), "history": probe.history})
                remaining[cache] -= 1
                if not remaining[cache]:
                    self._write_checkpoint(cache, saved)
            del probes, jobs
            gc.collect(0)
            self.check_budget("batched inner stage complete")
        results = []
        for candidate, cache, saved, cached_result in states:
            if cached_result is not None:
                results.append(cached_result)
                continue
            oof = np.zeros(len(frame), dtype=float)
            count = np.zeros(len(frame), dtype=int)
            for fit in saved["fits"]:
                indices = np.asarray(fit["valid_indices"])
                oof[indices] += fit["logits"]
                count[indices] += 1
            if not np.all(count == len(self.config.inner_seeds)):
                raise AssertionError("inner OOF coverage mismatch")
            result = {"candidate": candidate, "score": float(np.mean([f["auc"] for f in saved["fits"]])),
                "train_auc": float(np.mean([f["train_auc"] for f in saved["fits"]])), "oof": oof / count,
                "epochs": max(1, int(np.ceil(np.median([f["best_epoch"] for f in saved["fits"]])))),
                "checkpoint": str(cache)}
            self._remember_inner_result(cache, result)
            results.append(result)
        return results

    def _outer_fold(self, frame, train, test, fold, dataset, seed, head, control, store,
                    split_name, fixed_sigma=None, debug=None, selection_frame=None):
        identity = {"dataset": dataset, "seed": seed, "head": head, "control": control,
                    "fold": fold, "split": split_name, "fixed_sigma": fixed_sigma}
        final_cache = self._checkpoint("outer", identity)
        saved = self._load_checkpoint(final_cache)
        if saved is not None:
            self.selected.extend(saved["selected"])
            self.attention_paths.extend(saved.get("attention_paths", []))
            self.debug_rows.extend(saved.get("debug_predictions", []))
            return pd.DataFrame(saved["predictions"])
        self.check_budget("start outer fold")
        train_frame = frame.iloc[train].reset_index(drop=True)
        calibration_identity = self._inner_identity(identity, train_frame, control)
        folds = self._folds_for_identity(train_frame, calibration_identity,
                                         group_column="game_name" if control == "C9" else "group_key")
        if control in {"C1", "C2", "C3", "C4_front", "C4_back"}:
            source = (selection_frame if selection_frame is not None else frame).iloc[train].reset_index(drop=True)
            source_identity = self._inner_identity(identity, source, "main")
            source_folds = self._folds_for_identity(source, source_identity)
            winner, selection_meta = self._select(source, source_folds, store, source_identity, "main", seed)
        else:
            winner, selection_meta = self._select(train_frame, folds, store, calibration_identity, control, seed)
        inherited = inherited_candidate(winner["candidate"], head)
        self._precalibrate_inherited(train_frame, folds, winner, store, calibration_identity, control, seed)
        grid = ([replace(inherited, l2_C=c) for c in (.01, .1, 1., 10., 100.)]
                if head == "R0" else [inherited])
        if control == "main" and head == "R2-LSE":
            selected_result = winner
        else:
            results = self._candidates_inner(train_frame, folds, grid, store, calibration_identity, control, seed)
            selected_result = max(results, key=lambda result: result["score"])
        selected_records, prediction_frames, attention_paths, debug_predictions = [], [], [], []
        jobs = [(selected_result, control)]
        if control == "main" and head == "R2-LSE":
            if self.config.sigma_diagnostics:
                for sigma in range(len(store.sigmas)):
                    candidate = replace(inherited, sigma=sigma)
                    result = selected_result if sigma == inherited.sigma else self._candidate_inner(
                        train_frame, folds, candidate, store, {**calibration_identity, "diagnostic": "H3"}, control, seed)
                    jobs.append((result, f"H3_sigma_{store.sigmas[sigma]}"))
            if inherited.pca:
                candidate = replace(inherited, pca=False)
                jobs.append((self._candidate_inner(train_frame, folds, candidate, store,
                                                  {**calibration_identity, "diagnostic": "no_pca"},
                                                  control, seed), "no_pca"))
        def fit_group(selected_jobs):
            fitted, refit_jobs, refit_inputs = {}, [], []
            for selected, _ in selected_jobs:
                candidate = selected["candidate"]
                if candidate.key in {item[0].key for item in refit_inputs}:
                    continue
                self.check_budget("load resident refit slice")
                x = self._load_features(store, frame.clip_id, candidate, control, seed)
                refit_jobs.append(dict(x_train=IndexedFeatures(x, train), y_train=frame.iloc[train].label.to_numpy(),
                                       config=self.train_config(candidate), seed=seed * 100000 + fold * 1000 + 999,
                                       epochs=selected["epochs"], quad_train=frame.iloc[train].quad_id.to_numpy(),
                                       group_train=frame.iloc[train].group_key.to_numpy(),
                                       pca=candidate.pca))
                refit_inputs.append((candidate, x))
            from .batched import refit_probes_batched
            fit_started = time.monotonic()
            probes = refit_probes_batched(refit_jobs, device=self.config.device, max_jobs=4)
            stats = self._performance_stats()
            stats["outer_refit_calls"] += 1
            stats["outer_refits"] += len(refit_jobs)
            stats["outer_refit_seconds"] += time.monotonic() - fit_started
            self._record_execution_reports(probes)
            if len(probes) != len(refit_inputs):
                raise AssertionError("batched refit returned wrong number of probes")
            for probe, (candidate, x) in zip(probes, refit_inputs):
                logits, attention = probe.predict(IndexedFeatures(x, test), return_attention=True)
                debug_output = []
                if debug is not None and len(debug):
                    excluded = ~debug.group_key.isin(set(frame.iloc[train].group_key))
                    heldout_debug = debug[excluded]
                    if len(heldout_debug):
                        x_debug = self._load_features(store, heldout_debug.clip_id, candidate, "main", seed)
                        scores = probe.predict(x_debug)
                        for rec, score in zip(heldout_debug.to_dict("records"), scores):
                            debug_output.append({**rec, "head": head, "seed": seed, "fold": fold,
                                                 "logit": float(score), "training_seed": seed * 100000 + fold * 1000 + 999,
                                                 "group_excluded_from_training": True})
                fitted[candidate.key] = (np.asarray(logits), attention, debug_output,
                    {"best_epoch": probe.best_epoch, "trained_epochs": probe.epochs,
                     "validation_auc": None if not np.isfinite(probe.val_auc) else probe.val_auc,
                     **probe.outer_audit})
            del probes, refit_jobs, refit_inputs
            gc.collect(0)
            self.check_budget("batched outer refit complete")
            return fitted
        unique_jobs = list({selected["candidate"].key: (selected, result_control)
                            for selected, result_control in jobs}.values())
        refit_groups = ([[job] for job in unique_jobs] if getattr(store, "residency", None) == "layer_sigma"
                        else [unique_jobs])
        fitted = {}
        for group in refit_groups:
            fitted.update(fit_group(group))
        for selected, result_control in jobs:
            candidate = selected["candidate"]
            threshold = youden_threshold(train_frame.label, selected["oof"])
            inner_relative = pd.DataFrame({"quad_id": train_frame.quad_id, "logit": selected["oof"]})
            centered_inner = inner_relative.logit - inner_relative.groupby("quad_id").logit.transform("mean")
            centered_threshold = (threshold if control == "dataset_identity" else
                                  youden_threshold(train_frame.label, centered_inner))
            logits, attention, debug_output, outer_epochs = fitted[candidate.key]
            predicted = frame.iloc[test].copy()
            predicted["row"], predicted["head"], predicted["seed"], predicted["fold"] = self.config.row, head, seed, fold
            predicted["logit"], predicted["threshold"], predicted["control"] = logits, threshold, result_control
            columns = ["row", "dataset", "head", "seed", "fold", "clip_id", "label", "logit", "threshold",
                       "quad_id", "group_key", "law", "difficulty", "control"]
            prediction_frames.append(predicted[columns])
            selected_records.append({**identity, "control": result_control, **candidate.to_dict(),
                                     "layer_name": store.layers[candidate.layer], "sigma_name": store.sigmas[candidate.sigma],
                                     "threshold": threshold, "epochs": outer_epochs["best_epoch"],
                                     "inner_epochs": selected["epochs"], "outer_epochs": outer_epochs,
                                     "centered_threshold": centered_threshold,
                                     "inner_auc": selected["score"], "inner_train_auc": selected["train_auc"],
                                     "inner_checkpoint": selected["checkpoint"], "n_candidates": len(grid),
                                     "selection_identity": selection_meta["identity"],
                                     "selection_checkpoint": str(self._checkpoint("selection", selection_meta["identity"])),
                                     "screen_candidate_count": selection_meta["screen_candidate_count"],
                                     "refinement_candidate_count": selection_meta["refinement_candidate_count"],
                                     "epoch_policy": outer_epochs["policy"],
                                     "threshold_source": "selected candidate training-only inner OOF logits",
                                     "initialization_seed": seed * 100000 + fold * 1000 + 999})
            if result_control == "main":
                debug_predictions.extend(debug_output)
                if attention is not None:
                    attention_path = final_cache.with_suffix(".attention.npz")
                    attention_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = attention_path.with_name(attention_path.name + ".tmp")
                    with tmp.open("wb") as stream:
                        np.savez_compressed(stream, clip_id=predicted.clip_id.to_numpy(dtype=str),
                                            attention=np.asarray(attention), source_indices=np.asarray(store.meta.get("source_indices", [])))
                    os.replace(tmp, attention_path)
                    attention_paths.append({**identity, "path": str(attention_path)})
        predictions = pd.concat(prediction_frames, ignore_index=True)
        saved = {"predictions": predictions.to_dict("records"), "selected": selected_records,
                 "attention_paths": attention_paths, "debug_predictions": debug_predictions}
        self._write_checkpoint(final_cache, saved)
        self.selected.extend(selected_records)
        self.attention_paths.extend(attention_paths)
        self.debug_rows.extend(debug_predictions)
        return predictions

    def _run_cv(self, frame, dataset, control="main", store=None):
        store = store or self.store
        predictions = []
        for seed in (self.config.seeds if control == "main" else (0,)):
            working = shuffle_quad_labels(frame, seed) if control == "C1" else frame
            if control == "C9":
                names = [f"{dataset}/template5"]
            elif control == "LOCO":
                names = sorted(k for k in self.splits.get("splits", self.splits)
                               if k.startswith(f"{dataset}/loco_"))
                if not names:
                    raise ValueError(f"no frozen LOCO splits for {dataset}")
            else:
                names = [f"{dataset}/sgkf5_seed{seed}"]
            for split_name in names:
                folds = frozen_folds(working, self.splits, split_name,
                                     group_column="game_name" if control == "C9" else "group_key",
                                     allow_group_overlap=control == "LOCO", require_partition=control != "LOCO")
                for head in (self.config.heads if control == "main" else ("R2-LSE",)):
                    for fold, train, test in folds:
                        predictions.append(self._outer_fold(
                            working, train, test, fold, dataset, seed, head, control, store, split_name,
                            debug=self.debug_available[self.debug_available.dataset == dataset] if control == "main" else None,
                            selection_frame=frame))
            partial = pd.concat(predictions, ignore_index=True)
            atomic_csv(self.output / "partial" / f"{dataset}_{control}.csv", partial)
            atomic_json(self.output / "selected.json", {"meta": self.store.meta, "protocol": self.protocol,
                         "records": self.selected, "status": "in_progress"})
        result = pd.concat(predictions, ignore_index=True)
        for _, seed_head in result.groupby(["seed", "head", "control"]):
            if len(seed_head) != len(frame) or set(seed_head.clip_id) != set(frame.clip_id):
                raise AssertionError(f"incomplete outer OOF coverage for {dataset}/{control}")
        return result

    def _summarize(self, predictions, prefix):
        result = {}
        law_rows, difficulty_rows = [], []
        for (dataset, control, head), group in predictions.groupby(["dataset", "control", "head"], sort=False):
            seeds = {}
            for seed, seed_frame in group.groupby("seed", sort=True):
                self.check_budget(f"bootstrap {prefix}/{dataset}/{control}/{head}/seed{seed}")
                seeds[str(seed)] = evaluate_predictions(seed_frame, n_boot=self.config.n_boot,
                                                         seed=int(seed), device=self.config.device)
                def metric_row(metric, law, difficulty):
                    return {"row": self.config.row, "dataset": dataset, "control": control, "head": head,
                            "seed": int(seed), "law": law, "difficulty": difficulty,
                            **{k: metric[k] for k in METRICS}, "n_clips": metric["n_clips"],
                            "ci_json": json.dumps(metric["ci"])}
                law_rows.append(metric_row(seeds[str(seed)], "ALL", "ALL"))
                for law, law_frame in seed_frame.groupby("law", sort=False):
                    self.check_budget(f"stratified bootstrap law={law}")
                    metric = evaluate_predictions(law_frame, n_boot=self.config.n_boot, seed=int(seed), device=self.config.device)
                    law_rows.append(metric_row(metric, law, "ALL"))
                    for difficulty, part in law_frame.groupby("difficulty", sort=False):
                        self.check_budget(f"joint bootstrap law={law}, difficulty={difficulty}")
                        joint = metric if len(part) == len(law_frame) else evaluate_predictions(
                            part, n_boot=self.config.n_boot, seed=int(seed), device=self.config.device)
                        law_rows.append(metric_row(joint, law, difficulty))
                for difficulty, part in seed_frame.groupby("difficulty", sort=False):
                    self.check_budget(f"stratified bootstrap difficulty={difficulty}")
                    metric = seeds[str(seed)] if len(part) == len(seed_frame) else evaluate_predictions(
                        part, n_boot=self.config.n_boot, seed=int(seed), device=self.config.device)
                    row = metric_row(metric, "ALL", difficulty)
                    difficulty_rows.append(row)
                    law_rows.append(row)
            result[f"{dataset}/{control}/{head}"] = {
                "dataset": dataset, "control": control, "head": head, "per_seed": seeds,
                "mean": {k: float(np.mean([v[k] for v in seeds.values()])) for k in METRICS},
                "uncertainty_policy": "group bootstrap separately per seed; seed means have no pooled bootstrap CI"}
        atomic_csv(self.output / f"{prefix}per_law.csv", pd.DataFrame(law_rows))
        atomic_csv(self.output / f"{prefix}per_difficulty.csv", pd.DataFrame(difficulty_rows))
        return result

    def _write_debug(self):
        if not self.debug_rows:
            result = {"status": "pending_missing_features" if len(self.debug) else "not_applicable",
                      "reason": "no Debug clips scored" if len(self.debug) else "manifest contains no Debug clips",
                      "n_scored_clips": 0, "n_unscored_clips": len(self.debug), "missing_clip_ids": self.debug_missing}
            atomic_json(self.output / "debug_stability.json", result)
            return result
        frame = pd.DataFrame(self.debug_rows)
        atomic_csv(self.output / "debug_predictions.csv", frame)
        scene_keys = ["dataset", "head", "seed", "scene_id", "variant"]
        chosen_fold = frame.groupby(scene_keys, dropna=False)["fold"].transform("min")
        chosen = frame[frame.fold == chosen_fold]
        keys = ["dataset", "head", "seed", "clip_id", "scene_id", "variant"]
        clip_scores = chosen.groupby(keys, dropna=False).agg(logit=("logit", "mean"), n_models=("fold", "nunique")).reset_index()
        stable = clip_scores.groupby(["dataset", "head", "seed", "scene_id", "variant"]).agg(
            n_renders=("clip_id", "size"), score_mean=("logit", "mean"), score_std=("logit", "std"),
            score_min=("logit", "min"), score_max=("logit", "max")).reset_index()
        stable["score_range"] = stable.score_max - stable.score_min
        atomic_csv(self.output / "debug_stability.csv", stable)
        result = {
            "status": "pending_missing_features" if len(self.debug) > clip_scores.clip_id.nunique() else "complete",
            "n_scored_clips": int(clip_scores.clip_id.nunique()),
            "n_unscored_clips": int(len(self.debug) - clip_scores.clip_id.nunique()),
            "mean_render_score_std": float(stable.score_std.fillna(0).mean()),
            "mean_render_score_range": float(stable.score_range.mean()),
            "missing_clip_ids": self.debug_missing,
            "policy": "Use the smallest eligible Main outer fold per scene/head/seed, shared across all renders; exclude the Debug group from training",
            "limitation": "Report render variation under one selected fold model, not an ensemble of fold models"}
        atomic_json(self.output / "debug_stability.json", result)
        return result

    def _write_attention(self):
        values = {}
        for rec in self.attention_paths:
            with np.load(rec["path"], allow_pickle=False) as archive:
                for clip, attention in zip(archive["clip_id"], archive["attention"]):
                    values[f"{rec['dataset']}__{rec['head']}__seed{rec['seed']}__{clip}"] = attention
        if values:
            target = self.output / "attention_weights.npz"
            temp = target.with_name(target.name + ".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **values)
            os.replace(temp, target)
        atomic_json(self.output / "attention_index.json", {"records": self.attention_paths})

    def _dataset_identity(self):
        """The positive control has binary dataset metrics, never physical quad scores."""
        frame = self.training.copy()
        folds, merged = dataset_identity_folds(frame, self.splits)
        frame["physical_label"] = frame.label
        frame["label"] = (frame.dataset == "intphys2").astype(int)
        split_name = "dataset_identity/sgkf5_seed0"
        parts = [self._outer_fold(frame, train, test, fold, "dataset_identity", 0, "R2-LSE",
                                 "dataset_identity", self.store, split_name)
                 for fold, train, test in folds]
        predictions = pd.concat(parts, ignore_index=True)
        if len(predictions) != len(frame) or set(predictions.clip_id) != set(frame.clip_id):
            raise AssertionError("dataset identity OOF coverage mismatch")
        atomic_csv(self.output / "dataset_identity_predictions.csv", predictions)
        atomic_json(self.output / "dataset_identity_splits.json", merged)
        identity_records = [record for record in self.selected if record["control"] == "dataset_identity"]
        atomic_json(self.output / "dataset_identity_selected.json", {"status": "complete", "records": identity_records})
        self.selected[:] = [record for record in self.selected if record["control"] != "dataset_identity"]
        import torch
        from .metrics import _draw_counts
        groups, group_indices = np.unique(predictions.group_key.astype(str), return_inverse=True)
        _, score_bins = np.unique(predictions.logit.to_numpy(float), return_inverse=True)
        device = self.config.device
        y = torch.as_tensor(predictions.label.to_numpy(float), device=device, dtype=torch.float64)
        positive = torch.as_tensor((predictions.logit >= predictions.threshold).to_numpy(float),
                                   device=device, dtype=torch.float64)
        indices = torch.as_tensor(group_indices, device=device)
        bins = torch.as_tensor(score_bins, device=device)
        draws = _draw_counts(len(groups), self.config.n_boot, 0)
        values = []
        for start in range(0, len(draws), 128):
            self.check_budget("dataset identity bootstrap")
            weights = torch.as_tensor(draws[start:start + 128], device=device)[:, indices]
            wp, wn = weights * y, weights * (1 - y)
            ps, ns = wp.sum(1), wn.sum(1)
            pb = torch.zeros((len(weights), int(score_bins.max()) + 1), device=device, dtype=torch.float64)
            nb = torch.zeros_like(pb)
            pb.scatter_add_(1, bins.expand(len(weights), -1), wp)
            nb.scatter_add_(1, bins.expand(len(weights), -1), wn)
            auc = (pb * (nb.cumsum(1) - .5 * nb)).sum(1) / (ps * ns)
            ba = .5 * ((wp * positive).sum(1) / ps + (wn * (1 - positive)).sum(1) / ns)
            values.append(torch.stack((auc, ba), 1).cpu().numpy())
        values = np.concatenate(values)
        metrics = {name: float(values[0, i]) for i, name in enumerate(("auroc", "balanced_accuracy"))}
        if self.config.n_boot:
            metrics["ci"] = {name: {"lo": float(np.nanquantile(values[1:, i], .025)),
                                     "hi": float(np.nanquantile(values[1:, i], .975)),
                                     "n_valid": int(np.isfinite(values[1:, i]).sum())}
                             for i, name in enumerate(("auroc", "balanced_accuracy"))}
        return {"status": "complete", "head": "R2-LSE", "seed": 0, "n_folds": 5,
                "n_clips": len(predictions), "n_groups": len(groups), "n_boot": self.config.n_boot,
                **metrics, "label_mapping": {"intphys_dev": 0, "intphys2": 1},
                "expected_auroc": "approximately 1.0", "prediction_path": str(self.output / "dataset_identity_predictions.csv"),
                "split_path": str(self.output / "dataset_identity_splits.json"),
                "selected_path": str(self.output / "dataset_identity_selected.json"),
                "protocol": "independent nested R0 screen/R2-LSE refinement; frozen dataset seed0 folds merged by fold ID; training-only preprocessing/epoch/threshold", 
                "quad_metrics": "not applicable: labels encode dataset identity"}

    def _surprise(self):
        from .cv import frozen_folds
        rows, loss_summary = [], []
        factors = self.store.meta.get("surprise_x0_mse_factors")
        if factors is not None and (len(factors) != len(self.store.sigmas) or
                                    not np.isfinite(factors).all() or np.any(np.asarray(factors) < 0)):
            raise ValueError("invalid surprise x0-MSE conversion factors")
        for dataset, frame in self.training.groupby("dataset", sort=False):
            frame = frame.reset_index(drop=True)
            self.check_budget("surprise loading")
            values = self.store.surprise(frame.clip_id)
            if values is None:
                continue
            if values.shape[1] != len(self.store.sigmas):
                raise ValueError("surprise sigma axis mismatch")
            mean_seed = values.mean(axis=2)
            for sigma, sigma_name in enumerate(self.store.sigmas):
                valid_sigmas = self.store.meta.get("surprise_valid_sigmas")
                if (valid_sigmas is not None and sigma_name not in valid_sigmas) or (
                        valid_sigmas is None and str(sigma_name).casefold() in {"t0", "0", "0.0"}):
                    continue
                factor = float(factors[sigma]) if factors is not None else None
                loss_summary.append({"dataset": dataset, "sigma": sigma_name,
                                     "raw_mean": float(mean_seed[:, sigma].mean()),
                                     "x0_equivalent_mean": None if factor is None else float(mean_seed[:, sigma].mean() * factor),
                                     "x0_mse_factor": factor})
                for aggregation, raw_scores in (("mean", mean_seed[:, sigma].mean(axis=-1)),
                                            ("max", mean_seed[:, sigma].max(axis=-1))):
                    scores = raw_scores if factor is None else raw_scores * factor
                    for seed in self.config.seeds:
                        for fold, train, test in frozen_folds(frame, self.splits, f"{dataset}/sgkf5_seed{seed}"):
                            predicted = frame.iloc[test].copy()
                            predicted["row"], predicted["head"] = self.config.row, f"surprise_{aggregation}_{sigma_name}"
                            predicted["seed"], predicted["fold"], predicted["control"] = seed, fold, "H8_surprise"
                            predicted["logit"] = scores[test]
                            predicted["raw_logit"] = raw_scores[test]
                            predicted["loss_unit"] = "raw_native" if factor is None else "x0_equivalent_mse"
                            predicted["x0_mse_factor"] = np.nan if factor is None else factor
                            predicted["threshold"] = youden_threshold(frame.iloc[train].label, scores[train])
                            rows.append(predicted)
        if not rows:
            return {"status": "unavailable", "reason": "feature archive contains no surprise"}
        predicted = pd.concat(rows, ignore_index=True)
        atomic_csv(self.output / "surprise_predictions.csv", predicted)
        return {"status": "complete", "scores": self._summarize(predicted, "surprise_"),
                "loss_summary": loss_summary, "parameterization": self.store.meta.get("surprise_parameterization"),
                "x0_mse_formula": self.store.meta.get("surprise_x0_mse_formula"),
                "policy": "Raw archive unchanged; report x0-equivalent loss using explicit metadata factors; legacy files without factors are labelled raw_native"}

    def run(self):
        completed = self.output / "metrics.json"
        if self.config.debug_only:
            return self.run_debug_only()
        if self.config.resume and completed.exists():
            previous = json.loads(completed.read_text())
            if previous.get("status") == "complete" and previous.get("signature") == self.signature:
                return previous
        if completed.exists():
            os.replace(completed, self.output / "metrics.previous.json")
        try:
            main_parts = []
            for dataset, frame in self.training.groupby("dataset", sort=False):
                main_parts.append(self._run_cv(frame.reset_index(drop=True), dataset))
            main_all = pd.concat(main_parts, ignore_index=True)
            main = main_all[main_all.control == "main"].reset_index(drop=True)
            atomic_csv(self.output / "oof_predictions.csv", main)
            sigma = main_all[main_all.control.str.startswith("H3_sigma_")].reset_index(drop=True)
            no_pca = main_all[main_all.control == "no_pca"].reset_index(drop=True)
            if len(no_pca):
                atomic_csv(self.output / "pca_predictions.csv", no_pca)
            if len(sigma):
                atomic_csv(self.output / "sigma_predictions.csv", sigma)
            main_metrics = self._summarize(main, "")
            self._write_attention()
            debug = self._write_debug()
            control_parts, control_status = [], {}
            for control in self.config.controls:
                self.check_budget(f"start control {control}")
                if control == "C8":
                    predictions = center_quad_predictions(main[(main.seed == 0) & (main["head"] == "R2-LSE")])
                    if not len(predictions):
                        control_status[control] = {"status": "not_applicable", "reason": "diagnostic main omitted R2-LSE seed0"}
                        continue
                    thresholds = {(s["dataset"], s["head"], s["seed"], s["fold"]): s["centered_threshold"]
                                  for s in self.selected if s["control"] == "main"}
                    predictions["threshold"] = [thresholds[(r.dataset, r.head, r.seed, r.fold)]
                                                 for r in predictions.itertuples()]
                elif control == "C5":
                    predictions = self._run_pixel_controls()
                else:
                    parts = []
                    for dataset, frame in self.training.groupby("dataset", sort=False):
                        if control == "C9" and dataset != "intphys2":
                            continue
                        parts.append(self._run_cv(frame.reset_index(drop=True), dataset, control=control))
                    if not parts:
                        control_status[control] = {"status": "not_applicable"}
                        continue
                    predictions = pd.concat(parts, ignore_index=True)
                atomic_csv(self.output / "controls" / control / "oof_predictions.csv", predictions)
                control_parts.append(predictions)
                control_status[control] = {"status": "complete"}
                if control == "C5":
                    control_status[control]["shared_cache"] = self.c5_cache_provenance
            controls = pd.concat(control_parts, ignore_index=True) if control_parts else pd.DataFrame()
            if len(controls):
                atomic_csv(self.output / "controls_predictions.csv", controls)
                control_metrics = self._summarize(controls, "controls_")
            else:
                control_metrics = {}
            dataset_identity = self._dataset_identity()
            atomic_json(self.output / "controls.json", {"status": "complete", "controls": control_status,
                        "dataset_identity": dataset_identity,
                        "results": control_metrics, "C8_threshold_policy": "Youden on centered training-only inner OOF scores",
                        "LOCO_protocol": "hold out law; background group overlap across laws intentionally permitted",
                        "C3_protocol": "head-level time permutation; not video input permutation"})
            sigma_metrics = self._summarize(sigma, "sigma_") if len(sigma) else {}
            no_pca_metrics = self._summarize(no_pca, "no_pca_") if len(no_pca) else {}
            surprise = self._surprise()
            atomic_json(self.output / "surprise.json", surprise)
            atomic_json(self.output / "selected.json", {"status": "complete", "meta": self.store.meta,
                        "protocol": self.protocol, "records": self.selected,
                        "C5_shared_cache": self.c5_cache_provenance})
            self.check_budget("publish completion")
            full_protocol = (tuple(self.config.heads) == DEFAULT_HEADS and tuple(self.config.controls) == DEFAULT_CONTROLS
                             and tuple(self.config.seeds) == (0, 1, 2) and self.config.sigma_diagnostics
                             and self.config.n_boot == 2000 and self.config.max_epochs == 200 and self.config.patience == 20
                             and self.config.require_ready)
            result = {"status": "complete" if full_protocol else "diagnostic_complete", "row": self.config.row,
                      "signature": self.signature, "code_version": self.code_version,
                      "outer_epochs": [{**{k: r[k] for k in ("dataset", "head", "control", "seed", "fold")},
                                        **r["outer_epochs"]} for r in self.selected],
                      "protocol": self.protocol, "config": asdict(self.config),
                      "results": main_metrics, "controls": control_metrics, "sigma_results": sigma_metrics,
                      "dataset_identity": dataset_identity,
                      "no_pca_results": no_pca_metrics,
                      "surprise": surprise, "debug": debug, "elapsed_seconds": time.monotonic() - self.started,
                      "performance": dict(self._performance_stats()),
                      "primary_head": "R2-LSE", "score_direction": "positive=impossible; plausibility=-logit",
                      "resident_features": dict(self.store.timings)}
            if full_protocol:
                atomic_json(completed, result)
                (self.output / "incomplete.json").unlink(missing_ok=True)
            else:
                atomic_json(self.output / "diagnostic_metrics.json", result)
                atomic_json(self.output / "incomplete.json", {**self.progress, "status": "incomplete",
                            "reason": "explicit diagnostic configuration does not constitute the complete preregistered protocol"})
            return result
        except Exception as error:
            atomic_json(self.output / "incomplete.json", {**self.progress, "status": "incomplete",
                        "reason": str(error), "error_type": type(error).__name__,
                        "elapsed_seconds": time.monotonic() - self.started,
                        "checkpoint_directory": str(self.checkpoints), "resume_supported": True})
            raise

    def run_debug_only(self):
        """Fill delayed Debug features with the already selected Main-only models."""
        from .batched import refit_probes_batched
        completed = self.output / "metrics.json"
        if not completed.exists():
            raise ValueError("--debug-only requires a completed primary metrics.json")
        result = json.loads(completed.read_text())
        if result.get("status") != "complete" or result.get("signature") != self.signature:
            raise ValueError("Debug-only protocol must match the completed primary run")
        selected = json.loads((self.output / "selected.json").read_text())["records"]
        self.debug_rows = []
        try:
            for record in selected:
                if record["control"] != "main":
                    continue
                identity = {k: record[k] for k in ("dataset", "head", "seed", "fold", "split")}
                frame = self.training[self.training.dataset == record["dataset"]].reset_index(drop=True)
                folds = frozen_folds(frame, self.splits, record["split"])
                _, train, _ = next(f for f in folds if f[0] == record["fold"])
                debug = self.debug_available[(self.debug_available.dataset == record["dataset"]) &
                                            ~self.debug_available.group_key.isin(set(frame.iloc[train].group_key))]
                if not len(debug):
                    continue
                cache = self._checkpoint("debug", {**identity, "clip_ids": debug.clip_id.tolist()})
                saved = self._load_checkpoint(cache)
                if saved is not None:
                    self.debug_rows.extend(saved["predictions"])
                    continue
                self.check_budget(f"Debug-only refit {identity}")
                candidate = Candidate(**{k: record[k] for k in Candidate.__dataclass_fields__})
                x = self._load_features(self.store, frame.clip_id, candidate, "main", record["seed"])
                job = dict(x_train=IndexedFeatures(x, train), y_train=frame.iloc[train].label.to_numpy(),
                           config=self.train_config(candidate), seed=record["initialization_seed"],
                           epochs=record["inner_epochs"], quad_train=frame.iloc[train].quad_id.to_numpy(),
                           group_train=frame.iloc[train].group_key.to_numpy(),
                           pca=candidate.pca)
                probe = refit_probes_batched([job], device=self.config.device, max_jobs=4)[0]
                if (probe.outer_audit != {k: v for k, v in record["outer_epochs"].items()
                                          if k not in {"best_epoch", "trained_epochs", "validation_auc"}}
                        or probe.best_epoch != record["outer_epochs"]["best_epoch"]):
                    raise AssertionError("delayed Debug refit differs from the recorded outer model")
                x_debug = self._load_features(self.store, debug.clip_id, candidate, "main", record["seed"])
                scores = probe.predict(x_debug)
                predictions = [{**rec, "head": record["head"], "seed": record["seed"], "fold": record["fold"],
                                "logit": float(score), "training_seed": record["initialization_seed"],
                                "group_excluded_from_training": True}
                               for rec, score in zip(debug.to_dict("records"), scores)]
                atomic_json(cache, {"predictions": predictions})
                self.debug_rows.extend(predictions)
                del probe
                gc.collect(0)
            result["debug"] = self._write_debug()
            result["debug_updated_unix"] = time.time()
            result["debug_elapsed_seconds"] = time.monotonic() - self.started
            atomic_json(completed, result)
            (self.output / "debug_incomplete.json").unlink(missing_ok=True)
            return result
        except Exception as error:
            atomic_json(self.output / "debug_incomplete.json", {"status": "incomplete", "reason": str(error),
                        "checkpoint_directory": str(self.checkpoints), "resume_supported": True})
            raise

    @staticmethod
    def _c5_record_key(record):
        return tuple(record[field] for field in ("dataset", "control", "head", "seed", "fold", "split"))

    def _load_pixel_cache(self, target, completion, selected_path, key):
        """Restore predictions and their audited selection; never refit a hit."""
        def invalid(reason):
            raise ValueError(f"C5 shared cache {key} has no verified selection provenance ({reason}); "
                             "explicit cache rebuild is required; no automatic refitting was performed")
        if not selected_path.exists():
            invalid("missing selected sidecar")
        complete = json.loads(completion.read_text())
        provenance = json.loads(selected_path.read_text())
        if complete.get("status") != "complete" or provenance.get("schema_version") != 1:
            invalid("legacy or incomplete cache metadata")
        if (_digest(complete.get("identifier")) != key or provenance.get("cache_key") != key or
                _digest(provenance.get("identifier")) != key or
                complete.get("selected_path") != str(selected_path) or
                complete.get("selected_sha256") != _digest(provenance)):
            invalid("selected identity or digest mismatch")
        if complete.get("predictions_sha256") != hashlib.sha256(target.read_bytes()).hexdigest():
            invalid("prediction digest mismatch")
        producer = provenance.get("producer", {})
        if not all(producer.get(field) for field in ("row", "signature", "output_directory", "checkpoint_directory")):
            invalid("missing producer checkpoint source")
        records = provenance.get("records", [])
        if not records:
            invalid("empty selected records")
        result = pd.read_csv(target, keep_default_na=False)
        columns = ["dataset", "control", "head", "seed", "fold"]
        prediction_keys = set(result[columns].itertuples(index=False, name=None))
        seen, record_keys = set(), set()
        for record in records:
            try:
                identity = self._c5_record_key(record)
                fold_key = identity[:5]
                threshold = float(record["threshold"])
                source_policy = record["threshold_source"]
            except (KeyError, TypeError, ValueError):
                invalid("malformed selected record")
            if (identity in seen or record["control"] not in {"C5_gray32", "C5_frame_difference"} or
                    record["head"] != "R2-LSE" or record["seed"] != 0 or
                    record["split"] != f"{record['dataset']}/sgkf5_seed0"):
                invalid("duplicate or non-C5 selected record")
            seen.add(identity)
            record_keys.add(fold_key)
            if source_policy != "selected candidate training-only inner OOF logits":
                invalid("unverified threshold source")
            producer_root = Path(producer["checkpoint_directory"]).resolve()
            for field in ("inner_checkpoint", "selection_checkpoint"):
                checkpoint = Path(record.get(field, "")).resolve()
                if not checkpoint.is_relative_to(producer_root) or not checkpoint.is_file():
                    invalid(f"missing producer {field}")
            mask = np.ones(len(result), dtype=bool)
            for column, value in zip(columns, fold_key):
                mask &= result[column].to_numpy() == value
            if not mask.any() or not np.allclose(result.loc[mask, "threshold"], threshold, rtol=1e-12, atol=1e-12):
                invalid("selected threshold does not match cached predictions")
        if record_keys != prediction_keys:
            invalid("selected records do not cover cached prediction folds")
        source = {"cache_key": key, "predictions_path": str(target), "completion_path": str(completion),
                  "selected_path": str(selected_path), "producer": producer}
        self.selected[:] = [record for record in self.selected
                            if record.get("control") not in {"C5_gray32", "C5_frame_difference"}]
        self.selected.extend({**record, "C5_shared_cache": source} for record in records)
        self.c5_cache_provenance = source
        result["row"] = self.config.row
        return result

    def _run_pixel_controls(self):
        """Compute each C5 mode once, shared across model rows by protocol signature."""
        shared = self.root / "diffusion_encoder/results/intphys_v3/C5"
        shared.mkdir(parents=True, exist_ok=True)
        identifier = {"protocol": {k: v for k, v in self.protocol.items() if k != "feature_meta"},
                      "heads": ("R2-LSE",), "seeds": (0,), "inner_seeds": self.config.inner_seeds,
                      "epochs": self.config.max_epochs, "patience": self.config.patience,
                      "frames": str(self.config.frames_directory or self.root / "data/intphys_frames")}
        identifier["protocol"].pop("training_feature_stat_sha256", None)
        frame_stats = []
        for clip in self.training.clip_id:
            source = Path(identifier["frames"]) / f"{clip}.npy"
            stat = source.stat()
            frame_stats.append((clip, stat.st_size, stat.st_mtime_ns))
        identifier["frame_stat_sha256"] = _digest(frame_stats)
        key = _digest(identifier)
        target = shared / f"oof_{key}.csv"
        completion = shared / f"complete_{key}.json"
        selected_path = shared / f"selected_{key}.json"
        if target.exists() and completion.exists():
            return self._load_pixel_cache(target, completion, selected_path, key)
        lock = (shared / "compute.lock").open("a+")
        try:
            while True:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.check_budget("waiting for shared C5 baseline lock")
                    if target.exists() and completion.exists():
                        result = self._load_pixel_cache(target, completion, selected_path, key)
                        lock.close()
                        return result
                    time.sleep(min(30., max(.01, self.deadline - time.monotonic())))
        except Exception:
            lock.close()
            raise
        try:
            if target.exists() and completion.exists():
                return self._load_pixel_cache(target, completion, selected_path, key)
            rows = []
            for mode in ("gray32", "frame_difference"):
                store = PixelFeatureStore(self.config.frames_directory or self.root / "data/intphys_frames", mode,
                                          cache_directory=shared / "feature_cache" / mode, deadline_monotonic=self.deadline,
                                          clip_ids=self.training.clip_id, device=self.config.device)
                for dataset, frame in self.training.groupby("dataset", sort=False):
                    rows.append(self._run_cv(frame.reset_index(drop=True), dataset, f"C5_{mode}", store=store))
            result = pd.concat(rows, ignore_index=True)
            records = {self._c5_record_key(record): record for record in self.selected
                       if record.get("control") in {"C5_gray32", "C5_frame_difference"}}
            provenance = {"schema_version": 1, "cache_key": key, "identifier": identifier,
                          "producer": {"row": self.config.row, "signature": self.signature,
                                       "output_directory": str(self.output), "checkpoint_directory": str(self.checkpoints)},
                          "records": list(records.values())}
            atomic_csv(target, result)
            atomic_json(selected_path, provenance)
            atomic_json(completion, {"status": "complete", "identifier": identifier, "path": str(target),
                        "predictions_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                        "selected_path": str(selected_path), "selected_sha256": _digest(provenance)})
            return self._load_pixel_cache(target, completion, selected_path, key)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def run_readout(config: RunConfig):
    try:
        runner = ReadoutRunner(config)
    except Exception as error:
        output = output_path(config)
        atomic_json(output / ("debug_incomplete.json" if config.debug_only else "incomplete.json"),
                    {"status": "incomplete", "row": config.row, "stage": "initialization",
                     "reason": str(error), "error_type": type(error).__name__, "resume_supported": True})
        raise
    return runner.run()
