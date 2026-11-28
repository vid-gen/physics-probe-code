"""Build locked deterministic GMAT plans: one row per simulation, N camera outputs.

Examples (run with genesis_sim2 Python; no Genesis or GPU is imported):
  python build_plan_material.py --groups-a 48 --groups-b 48 --seed 20261109 --output ../plan_material.json
  python build_plan_material.py --trial --output ../trial/plan_trial.json
  python build_plan_material.py --candidates --output ../trial/plan_candidates.json

Only --replace permits changing an existing plan. --selection accepts a JSON
mapping material to candidate index (0/1/2 or "c0"/"c1"/"c2"). Defaults remain c0 for compatibility; release reproduction must pass the final selection.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from textures import MATERIALS, FAMILIES, PALETTE, CANDIDATES, PATTERNS, generate_assets, sha256, candidate_color

SPLIT_SEEDS = (91801, 91802, 91803)
RANGES = {"metal": ((2700., 8900.), (.25, .50)), "wood": ((450., 1000.), (.30, .55)),
          "plastic": ((850., 1450.), (.20, .40)), "rubber": ((1050., 1500.), (.55, .90)),
          "glass": ((2400., 2800.), (.20, .40)), "stone": ((2300., 3000.), (.40, .70))}
VOLUME = .45 ** 3
GEOMETRIES = {"box": dict(kind="box", size=[.45,.45,.45]),
              "cylinder": dict(kind="cylinder", radius=.45 / math.sqrt(math.pi), height=.45)}


def camera_configs():
    """Exact same yaw/elevation construction as camera_common.camera_configs."""
    original = dict(pos=[0., -7.8, 3.1], lookat=[0.,0.,.25], fov=46)
    p, look = np.asarray(original["pos"]), np.asarray(original["lookat"])
    ray = p - look
    distance = np.linalg.norm(ray)
    yaw = np.arctan2(ray[1], ray[0])
    elevation = np.arctan2(ray[2], np.linalg.norm(ray[:2]))
    result = dict(camera_a=original)
    for name, dy, de in [("yaw35", 35., 0.), ("elev15", 0., 15.)]:
        yy, ee = yaw + np.deg2rad(dy), elevation + np.deg2rad(de)
        new = look + distance * np.array([np.cos(ee)*np.cos(yy), np.cos(ee)*np.sin(yy), np.sin(ee)])
        result[name] = dict(pos=new.tolist(), lookat=look.tolist(), fov=46,
                            yaw_change_deg=dy, elevation_change_deg=de, distance=float(distance))
    return result


def candidate_index(value):
    if isinstance(value, str) and value.startswith("c"):
        value = value[1:]
    return int(value)


def appearance(material, family, candidate, texture_root, asset_root, shape):
    fi = FAMILIES.index(family)
    texture = Path(texture_root).resolve() / f"{material}_c{candidate}_{family}.png"
    mesh = Path(asset_root).resolve() / ("box_045_uv.obj" if shape == "box" else "cylinder_equalvolume_uv.obj")
    return dict(color_family=family, color_rgb=list(candidate_color(material, family, candidate)),
                surface=copy.deepcopy(CANDIDATES[material][candidate]),
                candidate_id=f"c{candidate}", candidate_index=candidate, texture_pattern=PATTERNS[material][candidate],
                texture_file=str(texture), texture_sha256=sha256(texture),
                texture_color_mode="final_rgb_no_extra_tint", visual_mesh_file=str(mesh), visual_mesh_sha256=sha256(mesh),
                collision_geometry="unchanged_primitive", geometry=copy.deepcopy(GEOMETRIES[shape]))


def decorate(row, configs):
    shape, design = row["shape"], row["design"]
    views = [("camera_a", "orig"), ("yaw35", "yaw35"), ("elev15", "elev15")] if design == "A" else [("camera_a", shape)]
    row["cameras"] = [dict(camera=camera, set=set_name, episode_id=f'{row["trajectory_id"]}_{set_name}_{camera}',
                           config=copy.deepcopy(configs[camera]), video_sha=None, state_sha=None)
                      for camera, set_name in views]
    row.update({k: row["cameras"][0][k] for k in ("episode_id", "camera", "set")})
    row.update(video_sha=None, state_sha=None, mode="sliding", gravity=9.81,
               frames=65, fps=32, resolution=[384,384], dt=1/256, steps_per_frame=8,
               settle_steps=32, seconds=2., prefix_frames=33, force=0., omega=0., damping=0., vz=0.,
               start_x=row["start"][0], start_y=row["start"][1], start_z=row["start"][2], mu=row["friction"],
               velocity_override=None, pulse_start_step=64, pulse_steps=128,
               force_direction=[1.,0.,0.], wall_x=None)
    return row


def make_plan(groups_a=48, groups_b=48, seed=20261109, selection=None, texture_root=None, asset_root=None):
    if not groups_a > 0 or not groups_b > 0 or groups_a % 4 or groups_b % 4:
        raise ValueError("Both group counts must be positive multiples of four for balanced families")
    selection_status = ("provisional_selected_after_visual_review" if selection is not None
                        else "provisional_pending_visual_review")
    selection = selection or {m: 0 for m in MATERIALS}
    configs = camera_configs()
    rows = []
    for di, (design, n_groups) in enumerate((("A", groups_a), ("B", groups_b))):
        rng = np.random.default_rng(np.random.SeedSequence([seed, di]))
        families = np.repeat(FAMILIES, n_groups // 4)
        rng.shuffle(families)
        trial_groups = {int(np.flatnonzero(families == family)[0]) for family in FAMILIES}
        split_maps = {}
        for split_seed in SPLIT_SEEDS:
            groups = list(range(n_groups))
            np.random.default_rng(split_seed).shuffle(groups)
            split_maps[str(split_seed)] = {g: "train" if i < n_groups//2 else "val" if i < 3*n_groups//4 else "test"
                                            for i,g in enumerate(groups)}
        for group in range(n_groups):
            speed, direction = float(rng.uniform(3.21,3.49)), float(rng.uniform(-6.5,6.5))
            start = [float(rng.uniform(-2.50,-2.40)), float(rng.uniform(-.18,.18)), .225]
            family = str(families[group])
            for material_idx, material in enumerate(MATERIALS):
                density_range, friction_range = RANGES[material]
                density, friction = float(rng.uniform(*density_range)), float(rng.uniform(*friction_range))
                for shape in (("box",) if design == "A" else ("box", "cylinder")):
                    tid = f"gmat_{design}_g{group:03d}_{material}_{shape}"
                    row = dict(schema_version=1, design=design, group=group, group_key=f"gmat_{design}_g{group:03d}",
                               material=material, material_idx=material_idx, shape=shape, trajectory_id=tid,
                               density=density, density_units="kg/m^3", friction=friction, volume=VOLUME,
                               mass=density*VOLUME, speed=speed, direction=direction, direction_units="degrees",
                               start=start.copy(), trial=group in trial_groups, plan_seed=seed,
                               appearance_selection_status=selection_status,
                               splits={s: mapping[group] for s,mapping in split_maps.items()})
                    row.update(appearance(material, family, candidate_index(selection[material]), texture_root, asset_root, shape))
                    for s in SPLIT_SEEDS:
                        row[f"split_{s}"] = row["splits"][str(s)]
                    rows.append(decorate(row, configs))
    return rows


def make_candidates(seed, texture_root, asset_root):
    rows = []
    configs = camera_configs()
    for material_idx, material in enumerate(MATERIALS):
        for candidate in range(len(CANDIDATES[material])):
            for family in FAMILIES:
                tid = f"gmat_candidate_{material}_c{candidate}_{family}"
                density = float(np.mean(RANGES[material][0]))
                row = dict(schema_version=1, design="CANDIDATE", group=0, group_key="gmat_candidate_fixed_motion",
                           material=material, material_idx=material_idx, shape="box", trajectory_id=tid,
                           density=density, friction=.35, volume=VOLUME, mass=density*VOLUME,
                           speed=3.35, direction=0., direction_units="degrees", start=[-2.45,0.,.225],
                           trial=True, plan_seed=seed, splits={}, scan_fixed_motion=True,
                           scan_physics_note="Diagnostic appearance scan uses shared mu=.35, not class-range samples")
                row.update(appearance(material, family, candidate, texture_root, asset_root, "box"))
                decorate(row, configs)
                row.update(frames=33, seconds=1., set="candidates")
                row["cameras"] = [dict(camera="camera_a", set="candidates", episode_id=f"{tid}_camera_a",
                                       config=copy.deepcopy(configs["camera_a"]), video_sha=None, state_sha=None)]
                row["episode_id"] = row["cameras"][0]["episode_id"]
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups-a", type=int, default=48)
    parser.add_argument("--groups-b", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--output", "--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trial", action="store_true", help="Select real plan's first group from each family per design")
    mode.add_argument("--candidates", action="store_true", help="64 fixed-motion candidate scans, 33 frames each")
    parser.add_argument("--texture-root", type=Path, default=Path(__file__).parent / "textures")
    parser.add_argument("--asset-root", type=Path, default=Path(__file__).parent / "assets")
    parser.add_argument("--selection", type=Path, help="JSON material-to-candidate mapping; defaults to provisional c0")
    parser.add_argument("--replace", action="store_true", help="Allow replacing differing plan, never implicit")
    args = parser.parse_args()
    generate_assets(args.texture_root, args.asset_root, seed=args.seed)
    selection = json.loads(args.selection.read_text()) if args.selection else None
    if selection is not None:
        if set(selection) != set(MATERIALS):
            parser.error("--selection must specify each of the six material names")
        for m,v in selection.items():
            if not 0 <= candidate_index(v) < len(CANDIDATES[m]):
                parser.error(f"Invalid candidate for {m}: {v}")
    rows = make_candidates(args.seed, args.texture_root, args.asset_root) if args.candidates else make_plan(
        args.groups_a, args.groups_b, args.seed, selection, args.texture_root, args.asset_root)
    if args.trial:
        rows = [r for r in rows if r["trial"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and json.loads(args.output.read_text()) != rows and not args.replace:
        raise RuntimeError(f"Existing plan differs: {args.output}; use --replace deliberately")
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.output), simulations=len(rows), videos=sum(len(r["cameras"]) for r in rows),
                         rows_by_design=dict(Counter(r["design"] for r in rows)),
                         trial_simulations=sum(r["trial"] for r in rows))))


if __name__ == "__main__":
    main()
