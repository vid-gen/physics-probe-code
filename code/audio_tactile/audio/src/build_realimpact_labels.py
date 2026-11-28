#!/usr/bin/env python
"""
Build a BEST-EFFORT material-label table for the 50 RealImpact objects.

[DEVIATION-RI-LABELS] RealImpact (Clarke et al., CVPR 2023) does NOT publish a
per-object material table anywhere we could find (checked: the paper + its
supplementary PDF, the project page https://samuelpclarke.com/realimpact/, the
GitHub repo samuel-clarke/RealImpact, and the per-object download zips whose
only "material" files are mesh TEXTURES material_0.png/.mtl, not physical-material
labels). The 7 material categories used by the dataset are stated in the paper
(Sec 4.2): ceramic, glass, wood, plastic, iron, polycarbonate, steel.

Labeling policy (documented, reproducible), in priority order:
  P1  Explicit cue in the RealImpact paper figures (Fig.16 transfer maps name
      example objects by material): "Steel Pan" -> 19_Pan=Steel,
      "Polycarb Cup" -> 22_Cup=Polycarbonate. Also "Iron Skillet"(17),
      "Wood Wine Glass"(33), "Wood Plate"(27/28), "Plastic Bowl"(48/49/50),
      "Ceramic Large Swan"(79), and the appendix "steel spoon" -> Metal*=Steel.
  P2  Material keyword in the RealImpact object name
      (Iron/Wood/Ceramic/Plastic/Glass -> that class; "Metal" -> Steel).
  P3  Name has no material keyword -> inferred from object type + the
      ObjectFolder-Real index material in data/material_labels.csv used only as a
      weak tie-breaker (that csv is NOT authoritative for RealImpact: it disagrees
      with the paper for 19_Pan and 22_Cup). These are flagged confidence=low.

confidence column: high | medium | low. label_source column records the rule.
Objects flagged medium/low were reviewed manually (see SELF_CHECK).
"""
import csv, os

OBJ_NAMES = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder/data/realimpact_object_names.txt")
OUT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder/data/material_labels_realimpact.csv")

LAB = {
    3:  ("Ceramic", "high", "name+paper"),
    4:  ("Ceramic", "high", "name"),
    9:  ("Ceramic", "high", "name"),
    17: ("Iron",    "high", "name+paper(IronSkillet)"),
    27: ("Wood",    "high", "name+paper(WoodPlate)"),
    28: ("Wood",    "high", "name"),
    31: ("Wood",    "high", "name"),
    32: ("Wood",    "high", "name"),
    33: ("Wood",    "high", "name+paper(WoodWineGlass)"),
    34: ("Wood",    "high", "name"),
    43: ("Iron",    "high", "name"),
    48: ("Plastic", "high", "name+paper(PlasticBowl)"),
    49: ("Plastic", "high", "name"),
    50: ("Plastic", "high", "name"),
    61: ("Ceramic", "high", "name"),
    63: ("Ceramic", "high", "name"),
    64: ("Ceramic", "high", "name"),
    65: ("Ceramic", "high", "name"),
    67: ("Iron",    "high", "name"),
    68: ("Wood",    "high", "name"),
    73: ("Plastic", "high", "name"),
    74: ("Ceramic", "high", "name"),
    75: ("Ceramic", "high", "name"),
    78: ("Ceramic", "high", "name"),
    79: ("Ceramic", "high", "name+paper(CeramicLargeSwan)"),
    80: ("Ceramic", "high", "name"),
    81: ("Wood",    "high", "name"),
    83: ("Wood",    "high", "name"),
    94: ("Glass",   "high", "name"),
    97: ("Plastic", "high", "name"),
    86: ("Steel", "medium", "name(Metal)+paper(steel spoon)"),
    89: ("Steel", "medium", "name(Metal)+paper(steel spoon)"),
    90: ("Steel", "medium", "name(Metal)+paper(steel spoon)"),
    91: ("Steel", "medium", "name(Metal)+paper(steel spoon)"),
    92: ("Steel", "medium", "name(Metal)+paper(steel spoon)"),
    19: ("Steel",         "medium", "paper(Fig16 'Steel Pan')"),
    22: ("Polycarbonate", "medium", "paper(Fig16 'Polycarb Cup')"),
    100:("Plastic",       "medium", "type(frisbee)"),
    23: ("Plastic",       "medium", "type(scoop)"),
    35: ("Polycarbonate", "medium", "type(measuring cup)+OFRidx"),
    36: ("Polycarbonate", "medium", "type(measuring cup)+OFRidx"),
    37: ("Steel",         "medium", "type(pie pan)+OFRidx"),
    93: ("Glass",         "medium", "type(goblet)"),
    10: ("Ceramic", "low", "OFRidx(weak)"),
    6:  ("Glass",   "low", "OFRidx(weak)"),
    51: ("Glass",   "low", "OFRidx(weak)"),
    59: ("Glass",   "low", "OFRidx(weak)"),
    60: ("Glass",   "low", "OFRidx(weak)"),
    62: ("Ceramic", "low", "type(planter pot)+OFRidx(weak)"),
    96: ("Polycarbonate", "low", "OFRidx(weak)"),
}

def main():
    names = [l.strip() for l in open(OBJ_NAMES) if l.strip()]
    rows = []
    missing = []
    for n in names:
        oid = int(n.split("_")[0])
        if oid not in LAB:
            missing.append(n); continue
        mat, conf, src = LAB[oid]
        rows.append({"object_id": oid, "name": n, "material": mat,
                     "confidence": conf, "label_source": src})
    rows.sort(key=lambda r: r["object_id"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["object_id","name","material","confidence","label_source"])
        wr.writeheader(); wr.writerows(rows)
    print(f"wrote {len(rows)} rows -> {OUT}")
    if missing:
        print("MISSING labels for:", missing)
    from collections import Counter, defaultdict
    permat = defaultdict(list)
    for r in rows: permat[r["material"]].append(r["object_id"])
    print(f"n_materials={len(permat)}")
    for m in sorted(permat, key=lambda k:-len(permat[k])):
        print(f"  {m:14s} {len(permat[m]):2d} objects  ids={sorted(permat[m])}")
    conf = Counter(r["confidence"] for r in rows)
    print("confidence:", dict(conf))
    ok = len(permat) >= 5 and all(len(v) >= 3 for v in permat.values())
    print("ACCEPT materials>=5 & each>=3 objects:", ok)

if __name__ == "__main__":
    main()
