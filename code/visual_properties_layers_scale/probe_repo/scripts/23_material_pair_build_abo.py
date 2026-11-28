"""Build the ABO material-pair dataset (plan M1 steps a-f).

Stages (``--stage``, default ``all``; every stage is resumable):

* ``census``   -- resolve ABO candidates; write ``census.parquet`` and the
  candidate-pool count tables ([V1.2] evidence).
* ``select``   -- material-balanced selection + phone-case top-up pool.
* ``segment``  -- reuse / SAM3 / flood-fill each selected image (GPU 1; long,
  run under nohup).  Per-image ``meta.json`` gives free resume.
* ``manifest`` -- qualified-instance manifest + ``_summary.json``.
* ``pairs``    -- S1 / S2(4 folds) / S3 cross-image pair table.
* ``audit``    -- 16 orig+mask overlays per material.

Interpreter:  ``CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src \
  /legacy_project_root/virtualenvs/dino/bin/python scripts/23_material_pair_build_abo.py --stage all``
(``/legacy_project_root/dinov3`` is added to ``sys.path`` for the ``my_code`` tree).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, "/legacy_project_root/dinov3")

DATA_ROOT = Path("/legacy_project_root/data/ABO_derived/material_pair")
RESULTS = REPO / "results" / "runs" / "material_pair" / "abo_build"
MANIFEST_DIR = REPO / "data" / "manifests"
MANIFEST_ABO = MANIFEST_DIR / "material_pair_abo.parquet"
MANIFEST_PAIRS = MANIFEST_DIR / "material_pair_abo_pairs.parquet"


def _limit_threads(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    try:
        import cv2

        cv2.setNumThreads(n)
    except Exception:
        pass


class Sam3Segmenter:
    """Duck-typed ``segment(image_rgb, prompt) -> [{"mask","score"}]`` over SAM3."""

    def __init__(self, device: str = "cuda:0") -> None:
        from my_code.sam3_segmenter import build_sam3

        self.model, self.processor = build_sam3(device=device)
        self.device = device

    def segment(self, image: Any, prompt: str) -> List[Dict[str, Any]]:
        from my_code.sam3_segmenter import segment_by_text

        return segment_by_text(image, prompt, self.model, self.processor, device=self.device)


def _prompt_fn(rec: Dict[str, Any]) -> str:
    from my_code.build_mass136_dataset import build_prompt

    return build_prompt(str(rec.get("product_type", "")))


def stage_census() -> None:
    from mass_probe.material_pair import abo

    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = abo.census()
    df.to_parquet(RESULTS / "census.parquet")
    print(f"[census] resolved={len(df)} images, conflicts_dropped={df.attrs.get('n_conflict_dropped')} "
          f"({time.time() - t0:.1f}s)", flush=True)

    nopc = df[df["product_type"] != abo.PHONE_CASE_PT]
    pool = {
        "n_listings_note": "see execution log; census resolves unique main_image_ids",
        "n_resolved_images": int(len(df)),
        "n_conflict_dropped": int(df.attrs.get("n_conflict_dropped", 0)),
        "material_counts_all": {k: int(v) for k, v in df["material"].value_counts().items()},
        "material_counts_excl_phone_case": {k: int(v) for k, v in nopc["material"].value_counts().items()},
        "phone_case_material_counts": {
            k: int(v) for k, v in
            df[df["product_type"] == abo.PHONE_CASE_PT]["material"].value_counts().items()
        },
        "per_material_product_type_ge20_excl_pc": {},
    }
    for mat in list(abo.MATERIALS_8) + ["paper", "synthetic"]:
        sub = nopc[nopc["material"] == mat]
        vc = sub["product_type"].value_counts()
        pool["per_material_product_type_ge20_excl_pc"][mat] = {
            "total": int(len(sub)),
            "n_product_types": int(vc.shape[0]),
            "n_pt_ge20_images": int((vc >= 20).sum()),
        }
    (RESULTS / "census_pool_counts.json").write_text(json.dumps(pool, indent=2, ensure_ascii=False))
    print("[census] wrote census_pool_counts.json", flush=True)


def stage_select() -> None:
    from mass_probe.material_pair import abo

    census_path = RESULTS / "census.parquet"
    if not census_path.is_file():
        stage_census()
    import pandas as pd

    df = pd.read_parquet(census_path)
    t0 = time.time()
    reuse = abo.build_reuse_index()
    (RESULTS / "reuse_index.json").write_text(json.dumps({k: list(v) for k, v in reuse.items()}))
    sel = abo.select_candidates(df, list(reuse.keys()))
    sel.to_parquet(RESULTS / "selection.parquet")
    n_reuse_in_sel = int(sel["image_id"].isin(set(reuse)).sum())
    print(f"[select] reuse_index={len(reuse)} selected={len(sel)} "
          f"(topup={int(sel['is_topup'].sum())}, reuse_in_sel={n_reuse_in_sel}) "
          f"({time.time() - t0:.1f}s)", flush=True)
    counts = sel[~sel["is_topup"]].groupby("material").agg(
        n=("image_id", "size"), n_pt=("product_type", "nunique")).to_dict("index")
    print("[select] per material (main):", {k: (v["n"], v["n_pt"]) for k, v in counts.items()}, flush=True)


def stage_segment(limit: int | None, device: str) -> None:
    from mass_probe.material_pair import abo

    sel_path = RESULTS / "selection.parquet"
    if not sel_path.is_file():
        stage_select()
    import pandas as pd

    sel = pd.read_parquet(sel_path)
    reuse = {k: tuple(v) for k, v in json.loads((RESULTS / "reuse_index.json").read_text()).items()}
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    recs = sel.to_dict("records")
    if limit:
        recs = recs[:limit]

    def _needs_sam3(r: Dict[str, Any]) -> bool:
        return (str(r["image_id"]) not in reuse) and not (DATA_ROOT / str(r["image_id"]) / "meta.json").is_file()

    n_need = sum(_needs_sam3(r) for r in recs)
    segmenter = None
    if n_need > 0:
        print(f"[segment] loading SAM3 on {device} ({n_need} images need fresh segmentation)", flush=True)
        segmenter = Sam3Segmenter(device=device)
    else:
        print("[segment] all images reuse-able or already done; skipping SAM3 load", flush=True)

    metas: List[Dict[str, Any]] = []
    ok = 0
    t0 = time.time()
    status_path = RESULTS / "segment_status.json"
    for i, r in enumerate(recs):
        m = abo.process_image(r, DATA_ROOT, reuse, segmenter=segmenter, prompt_fn=_prompt_fn)
        metas.append(m)
        if m.get("qualified"):
            ok += 1
        if (i + 1) % 100 == 0 or (i + 1) == len(recs):
            rate = (i + 1) / max(1e-6, time.time() - t0)
            status = {"processed": i + 1, "total": len(recs), "qualified": ok,
                      "rate_per_s": round(rate, 2),
                      "eta_min": round((len(recs) - i - 1) / max(1e-6, rate) / 60, 1)}
            status_path.write_text(json.dumps(status, indent=2))
            print(f"[segment] {i + 1}/{len(recs)} qualified={ok} {rate:.1f}/s "
                  f"ETA {status['eta_min']}min", flush=True)

    pd.DataFrame(metas).to_parquet(RESULTS / "metas.parquet")
    print(f"[segment] done: {len(metas)} processed, {ok} qualified, "
          f"{time.time() - t0:.1f}s", flush=True)


def _collect_metas(sel: "Any") -> List[Dict[str, Any]]:
    metas: List[Dict[str, Any]] = []
    for iid in sel["image_id"].astype(str):
        mp = DATA_ROOT / iid / "meta.json"
        if mp.is_file():
            try:
                metas.append(json.loads(mp.read_text()))
            except Exception:
                pass
    return metas


def stage_manifest() -> None:
    from mass_probe.material_pair import abo
    import pandas as pd

    sel = pd.read_parquet(RESULTS / "selection.parquet")
    metas = _collect_metas(sel)
    manifest = abo.build_manifest(metas)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(MANIFEST_ABO)
    manifest.to_parquet(RESULTS / "material_pair_abo.parquet")

    summary = abo.summarize(manifest, metas)
    (DATA_ROOT / "_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (RESULTS / "_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[manifest] {len(manifest)} qualified instances -> {MANIFEST_ABO}", flush=True)
    for mat in abo.MATERIALS_8:
        s = summary["materials"][mat]
        print(f"  {mat:16s} n={s['n_qualified']:4d} target={s['target']} meets={s['meets_target']} "
              f"pt={s['n_product_types']} topup={s['n_topup']}", flush=True)


def stage_pairs() -> None:
    from mass_probe.material_pair import pairs as P
    import pandas as pd

    manifest = pd.read_parquet(MANIFEST_ABO)
    instances = manifest[["image_id", "material", "product_type"]].to_dict("records")
    t0 = time.time()
    rows = P.build_all_pairs(instances)
    df = pd.DataFrame(rows)[list(P.PAIR_COLUMNS)]
    df.to_parquet(MANIFEST_PAIRS)
    df.to_parquet(RESULTS / "material_pair_abo_pairs.parquet")
    print(f"[pairs] {len(df)} pairs -> {MANIFEST_PAIRS} ({time.time() - t0:.1f}s)", flush=True)
    tab = df.groupby(["split_name", "subset", "test_kind"]).agg(
        n=("label", "size"), n_same=("label", "sum")).reset_index()
    tab.to_csv(RESULTS / "pairs_summary.csv", index=False)
    print(tab.to_string(index=False), flush=True)


def stage_audit() -> None:
    from mass_probe.material_pair import abo
    import pandas as pd

    manifest = pd.read_parquet(MANIFEST_ABO)
    for mat in abo.MATERIALS_8:
        p = abo.make_audit_collage(manifest, DATA_ROOT, mat)
        if p:
            print(f"[audit] {mat} -> {p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ABO material-pair dataset (plan M1)")
    ap.add_argument("--stage", default="all",
                    choices=["census", "select", "segment", "manifest", "pairs", "audit", "all"])
    ap.add_argument("--limit", type=int, default=None, help="cap #images in segment stage (smoke)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    _limit_threads(args.threads)

    if args.stage in ("census", "all"):
        stage_census()
    if args.stage in ("select", "all"):
        stage_select()
    if args.stage in ("segment", "all"):
        stage_segment(args.limit, args.device)
    if args.stage in ("manifest", "all"):
        stage_manifest()
    if args.stage in ("pairs", "all"):
        stage_pairs()
    if args.stage in ("audit", "all"):
        stage_audit()


if __name__ == "__main__":
    main()
