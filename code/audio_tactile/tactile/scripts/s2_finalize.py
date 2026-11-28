"""S2 finalize (additional encoders): when every S2 encoder is resolved (EXTRACT_DONE or listed as failed),
write configs/S2_new_configs.csv and touch markers/S2_EXTRACT_DONE (or S2_EXTRACT_PARTIAL)."""
import os

import csv
import json
import re
import sys
from pathlib import Path

TE = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile"))
W = TE / "work"
sys.path.insert(0, str(W / "src"))
ENCS = ["dinov2-vitb14", "mae-vitb16", "ijepa-vith14", "vjepa1-vitl16", "unitouch", "anytouch", "t3-large",
        "sparsh-dino-base-rand", "pixel32gray"]
NB = {"dinov2-vitb14": 12, "mae-vitb16": 12, "ijepa-vith14": 32, "vjepa1-vitl16": 24}

try:
    from touch_probe.s2_registry import NOTES
except Exception:
    NOTES = {}

failed_f = W / "outputs/S2_failed_encs.txt"
failed = set(failed_f.read_text().split()) if failed_f.exists() else set()
done = {e for e in ENCS if (W / f"outputs/setup_{e}/EXTRACT_DONE").exists()}
if len(done | failed) < len(ENCS):
    print("not all resolved yet:", sorted(set(ENCS) - done - failed))
    sys.exit(0)

rows = []
for e in ENCS:
    if e not in done:
        continue
    meta = json.loads((W / f"outputs/setup_{e}/extract_meta.json").read_text())
    for stem, f in sorted(meta["files"].items()):
        m = re.match(rf"^{re.escape(e)}_([a-z]+)_(.+?)(?:_L(\d+))?$", stem)
        inp, pool, lay = m.group(1), m.group(2), m.group(3)
        layer = int(lay) if lay else NB.get(e, "last")
        note = NOTES.get(e, "")
        if e == "pixel32gray":
            note += "; engine must fit PCA(768) on the training materials of each fold (touch_probe.encoders_pixel.fit_pca_on_train)"
        rows.append({"config": stem, "enc": e, "input": inp, "pool": pool, "layer": layer,
                     "is_last_layer": lay is None, "feature_file": f["path"], "rows": f["rows"], "dim": f["dim"],
                     "sha256": f["sha256"], "needs_pca_768": e == "pixel32gray", "note": note})
out = W / "configs/S2_new_configs.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
print(f"wrote {out} ({len(rows)} configs)")
if failed or len(done) < len(ENCS):
    (TE / "markers/S2_EXTRACT_PARTIAL").write_text("failed: " + " ".join(sorted(set(ENCS) - done)) + "\n")
else:
    (TE / "markers/S2_EXTRACT_DONE").write_text(f"{len(rows)} configs in {out}\n")
