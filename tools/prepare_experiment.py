"""List or install the published input archives for one experiment and model."""
import argparse
from pathlib import Path
import sys
import zipfile

from install_artifacts import install, read_catalog


ROOT = Path(__file__).resolve().parents[1]
DATASET = "Agnoto/physics-probe-artifacts"
MAIN = "raw-genesis-main-001.zip"
MANIFESTS = "manifests-001.zip"

# Each model is the next path component after the prefix in MODEL_PACKAGES.csv.
# The remaining archives supply shared samples, labels, or editors.
MODEL_TASKS = {
    "genesis-future": ("readouts/interventions_editors/fixed_future_heads", [MAIN]),
    "genesis-states": ("readouts/genesis_states_dynamics/table3_table14_first_round", [MAIN]),
    "genesis-direction": ("readouts/genesis_states_dynamics/table15_direction", [MAIN]),
    "intphys2": ("readouts/events_physion_depth/intphys", []),
    "collision": ("readouts/events_physion_depth/ssv2", []),
    "physion": ("readouts/events_physion_depth/physion", []),
    "single-image": ("readouts/visual_properties_layers_scale/single_image", []),
    "property-layers": ("readouts/visual_properties_layers_scale/layerwise", []),
    "genesis-friction-scale": ("readouts/visual_properties_layers_scale/genesis_friction", [MAIN]),
    "pooled-edits": ("editors/pooled_leace", [MAIN, "readouts-interventions-editors-001.zip"]),
    "full-paco": ("paco_material_abo_mass/readouts", []),
    "abo-mass-unified": ("paco_material_abo_mass/readouts", []),
    "abo-mass-layers": ("paco_material_abo_mass/readouts", []),
}
CONTROLS = "readouts-observation-controls-001.zip"
# In these experiments all models' components are distributed in the same ZIP.
PACKAGE_TASKS = {
    "abo-mass-data": ["raw-abo-mass-001.zip"],
    "abo-material-data": ["raw-abo-material-001.zip"],
    "temporal-controls": [MAIN, CONTROLS],
    "viewpoint-controls": [MAIN, "raw-genesis-viewpoints-001.zip", CONTROLS],
    "shape-controls": [MAIN, "raw-genesis-new-shapes-001.zip", CONTROLS],
    "material-controls": ["raw-genesis-materials-001.zip", CONTROLS],
    "audio-touch": ["readouts-audio-tactile-001.zip"],
    "native-edits": [MAIN, "editors-native-vjepa21-001.zip", "readouts-interventions-editors-001.zip"],
    "native-edits-decorrelated": ["raw-genesis-decorrelated-friction-001.zip",
                                  "editors-native-vjepa21-001.zip", "readouts-interventions-editors-001.zip"],
    "native-depth": [],
}


def model_archives(task):
    prefix, _ = MODEL_TASKS[task]
    by_model = {}
    for row in read_catalog(ROOT / "MODEL_PACKAGES.csv"):
        group = row["group"]
        if not group.startswith(prefix + "/"):
            continue
        parts = group.removeprefix(prefix + "/").split("/")
        if task == "full-paco" and not parts[-1].startswith("paco_"):
            continue
        if task == "abo-mass-layers" and parts[-1] != "abo_mass_layerwise":
            continue
        if task == "abo-mass-unified" and parts[-1] != "abo_mass_unified_ridge":
            continue
        by_model.setdefault(parts[0], set()).add(row["archive"])
    return by_model


def fetch_missing(archive_dir, names, catalog, revision="main"):
    missing = []
    for name in names:
        path = archive_dir / name
        if not path.is_file() or path.stat().st_size != catalog[name]:
            missing.append(name)
    if not missing:
        return
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        raise SystemExit("Install the downloader with: python -m pip install huggingface_hub\n"
                         "Or supply the listed ZIPs using --archive-dir.")
    commit = HfApi().dataset_info(DATASET, revision=revision).sha
    print(f"Downloading from {DATASET} at {commit}", flush=True)
    for name in missing:
        hf_hub_download(repo_id=DATASET, repo_type="dataset", revision=commit, filename=name,
                        local_dir=archive_dir)


def show_model_source(model):
    aliases = {"ltx25": "ltx25_22b", "videomaev2_vitg": "videomaev2_g",
               "videoprism_large": "videoprism_l", "vda_b": "video_depth_anything_vitb",
               "cosmos25_2b_post": "cosmos25_2b"}
    key = aliases.get(model, model.removesuffix("_frame"))
    for row in read_catalog(ROOT / "MODEL_SOURCES.csv"):
        if row["model_key"] == key:
            print(f"Backbone: {row['official_entry']}")
            print(f"Original extraction environment: env/{row['conda_env']}/")
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=sorted(MODEL_TASKS.keys() | PACKAGE_TASKS.keys()))
    parser.add_argument("--model", help="Exact configuration ID. Give just the task to see its models.")
    parser.add_argument("--install", action="store_true", help="Download missing ZIPs and install them.")
    parser.add_argument("--revision", default="main", help="Dataset branch, tag, or commit to download.")
    parser.add_argument("--archive-dir", type=Path, default=ROOT / "artifacts_download",
                        help="Read or cache the selected ZIPs here.")
    args = parser.parse_args()
    if args.task is None:
        if args.model or args.install:
            parser.error("Choose a task first.")
        parser.print_help()
        return
    # The Genesis main archive carries the target values and original test splits
    # used by the fixed future readouts in its own metadata.
    names = set() if args.task == "genesis-future" else {MANIFESTS}
    if args.task in MODEL_TASKS:
        choices = model_archives(args.task)
        if not args.model:
            print("Available model IDs: " + ", ".join(sorted(choices)))
            if args.install:
                parser.error("Choose one of the model IDs with --model.")
            return
        if args.model not in choices:
            parser.error("Available model IDs: " + ", ".join(sorted(choices)))
        show_model_source(args.model)
        names.update(choices[args.model])
        names.update(MODEL_TASKS[args.task][1])
    else:
        if args.model:
            parser.error("This task uses a shared set of ZIPs. Run it without --model.")
        names.update(PACKAGE_TASKS[args.task])
    catalog = {r["archive"]: int(r["bytes"]) for r in read_catalog(ROOT / "ARCHIVES.csv")}
    names = sorted(names)
    for name in names:
        print(f"{catalog[name] / 1e6:9.1f} MB  {name}")
    print(f"Total ZIP size: {sum(catalog[n] for n in names) / 1e6:.1f} MB", flush=True)
    if args.install:
        archives = args.archive_dir.resolve()
        fetch_missing(archives, names, catalog, args.revision)
        install(ROOT, archives, names)
        if args.task in ("abo-mass-data", "abo-material-data"):
            from prepare_abo import check_inputs, print_environment

            check_inputs(ROOT, "mass" if args.task == "abo-mass-data" else "material")
            print_environment(ROOT)
    else:
        print("Append --install to download and unpack these archives.")
    if args.task == "genesis-future" and args.model == "dinov3_vitl16":
        print("After backbone setup: python tools/reproduce_dinov3_future.py run "
              "--weights models/dinov3-vitl16 --device cuda")
    else:
        print("Extraction and evaluation commands: see the experiment index in README.md.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
