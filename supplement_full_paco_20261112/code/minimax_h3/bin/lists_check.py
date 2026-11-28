"""Compare the actual instance and pair lists used by two PACO evaluations."""
import argparse
import json
from pathlib import Path


def read_lines(path):
    return sorted(path.read_text().splitlines())


def compare_lists(new, ref):
    result = {}
    for name in ("instances_kept.txt", "instances_used.txt", "pairs_all.tsv"):
        left, right = new / name, ref / name
        if name == "instances_kept.txt" and not left.exists() and not right.exists():
            continue
        for path in (left, right):
            if not path.is_file():
                raise FileNotFoundError(f"Required comparison list is missing: {path}")
        a, b = read_lines(left), read_lines(right)
        result[name] = {"new_count": len(a), "ref_count": len(b), "equal": a == b}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new", "ref", "pred", "out"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    reference_pairs = Path(args.ref) / "prediction_test_pairs.tsv"
    for path in (Path(args.pred), reference_pairs):
        if not path.is_file():
            raise FileNotFoundError(f"Required prediction comparison input is missing: {path}")
    result = compare_lists(Path(args.new), Path(args.ref))
    import pandas as pd
    frame = pd.read_parquet(args.pred)
    frame = frame[frame.readout == "R3"]
    columns = ["split_name", "image_id_a", "ann_id_a", "image_id_b", "ann_id_b", "label", "test_kind"]
    lines = [f"{sp}\t{int(ia)}_{int(aa)}\t{int(ib)}_{int(ab)}\t{int(y)}\t{kind}"
             for sp, ia, aa, ib, ab, y, kind in frame[columns].itertuples(index=False)]
    result["prediction_test_pairs"] = {"count": len(lines), "equal": sorted(lines) == read_lines(reference_pairs)}
    ok = all(value["equal"] for value in result.values() if "equal" in value)
    result["all_equal"] = ok
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
