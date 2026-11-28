"""Instance lists / pair lists and their sha256 (shared by readout_wrap and lists_ref)."""
import hashlib
import json
from pathlib import Path


def _sha_lines(lines):
    h = hashlib.sha256()
    for s in sorted(lines):
        h.update((s + "\n").encode())
    return h.hexdigest()


def dump_lists(ctx, d: Path, drop_keys=None):
    d.mkdir(parents=True, exist_ok=True)
    can = ctx.canon
    sid = [f"{int(i)}_{int(a)}" for i, a in zip(can["image_id"], can["ann_id"])]
    rows = ctx.rows_in_use()
    inst = [sid[r] for r in rows]
    (d / "instances_used.txt").write_text("\n".join(sorted(inst)) + "\n")
    pair_lines = []
    test_lines = []
    for sp, sd in ctx.splits.items():
        for part, ps in (("train", sd.train), ("val", sd.val)):
            for a_, b_, y in zip(ps.ia, ps.ib, ps.y):
                pair_lines.append(f"{sp}\t{part}\t{sid[a_]}\t{sid[b_]}\t{int(y)}")
        for t in sd.tests:
            for a_, b_, y in zip(t.ia, t.ib, t.y):
                ln = f"{sp}\ttest:{t.kind}:{t.group}\t{sid[a_]}\t{sid[b_]}\t{int(y)}"
                pair_lines.append(ln)
                test_lines.append(ln)
    (d / "pairs_all.tsv").write_text("\n".join(sorted(pair_lines)) + "\n")
    kept = None
    if drop_keys is not None:
        dk = set((int(x[0]), int(x[1])) for x in drop_keys)
        kept = [s_ for s_, i, a in zip(sid, can["image_id"], can["ann_id"]) if (int(i), int(a)) not in dk]
        (d / "instances_kept.txt").write_text("\n".join(sorted(kept)) + "\n")
    info = {"n_instances_kept": None if kept is None else len(kept),
            "instances_kept_sha256": None if kept is None else _sha_lines(kept),
            "n_instances_used": len(inst), "instances_used_sha256": _sha_lines(inst),
            "n_pairs_all": len(pair_lines), "pairs_all_sha256": _sha_lines(pair_lines),
            "n_pairs_test": len(test_lines), "pairs_test_sha256": _sha_lines(test_lines),
            "n_drop_instances": ctx.drop_desc.get("n_drop_instances"),
            "note": "sha256 = sorted lines joined with '\\n'; instance = '<image_id>_<ann_id>'; pair line = split\\tpart\\tinstance_a\\tinstance_b\\tlabel"}
    (d / "lists_sha256.json").write_text(json.dumps(info, indent=1))
    print(f"[readout_wrap] lists -> {d}: {json.dumps(info)}", flush=True)


