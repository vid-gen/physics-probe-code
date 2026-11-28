"""Convert the additional-encoder table configs/S2_new_configs.csv into an engine config table
(engine/tables/extra/S2.csv; same protocol as S1: P0;P1supcon;P1pair x split 0;1;2).
config = <enc>__<input>__<pool>__L<layer|last>; enc (summary name) = <enc>-<input>[-L<layer>];
group S2 = last layer, S2_layers = intermediate layers; pixel32gray -> feat_transform pca768_train."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
TE = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile"))
W = TE / "work"
src = W / "configs" / "S2_new_configs.csv"
out = W / "engine" / "tables" / "extra" / "S2.csv"
s = pd.read_csv(src, dtype=str, keep_default_na=False)
rows = []
for r in s.itertuples(index=False):
    last = r.is_last_layer == "True"
    f = Path(r.feature_file)
    assert f.is_absolute() and f.exists(), f
    import hashlib
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    a = np.load(f, mmap_mode="r")
    assert a.shape == (29104, int(r.dim)) and a.dtype == np.float32, (f, a.shape, a.dtype)
    lay = r.layer
    rows.append({"config": f"{r.enc}__{r.input}__{r.pool}__L{lay}",
                 "enc": f"{r.enc}-{r.input}" + ("" if last else f"-L{lay}"),
                 "pool": r.pool, "model": "external", "input": r.input, "layer": lay,
                 "feature_file": str(f),
                 "ready_marker": str(TE / "markers" / f"S2_{r.enc}_EXTRACT_DONE"),
                 "env": "", "methods": "P0;P1supcon;P1pair", "split_seeds": "0;1;2",
                 "group": "S2" if last else "S2_layers",
                 "note": (r.note + f"; dim {r.dim}; sha256 {r.sha256[:12]}").replace(",", ";"),
                 "feat_transform": "pca768_train" if r.needs_pca_768 == "True" else ""})
t = pd.DataFrame(rows)
assert not t.config.duplicated().any()
for m in t.ready_marker.unique():
    assert Path(m).exists(), m
sys.path.insert(0, str(W / "engine"))
import grid
tmp = out.with_name(".S2.csv.tmp")
if out.exists():
    sys.exit(f"{out} exists; not overwriting")
t.to_csv(tmp, index=False)
grid.load_tables([W / "engine" / "tables" / "grid_S1.csv", tmp])
import os
os.replace(tmp, out)
print(f"wrote {out}: {len(t)} configs, {len(t) * 9} eval units; groups {t.group.value_counts().to_dict()}")
