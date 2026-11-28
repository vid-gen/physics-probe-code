"""Deterministic CPU-only material textures and UV visual meshes.

No Genesis import: collision geometry is never created or modified here. PNGs
contain their final family colors (the renderer must not multiply color again).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

MATERIALS = ("metal", "wood", "plastic", "rubber", "glass", "stone")
FAMILIES = ("F0", "F1", "F2", "F3")
PALETTE = {
    "metal": [(0.76, 0.78, 0.80), (0.76, 0.58, 0.24), (0.76, 0.39, 0.28), (0.22, 0.25, 0.29)],
    "wood": [(0.78, 0.72, 0.60), (0.69, 0.49, 0.24), (0.55, 0.28, 0.19), (0.29, 0.20, 0.14)],
    "plastic": [(0.77, 0.79, 0.80), (0.80, 0.64, 0.20), (0.70, 0.27, 0.23), (0.14, 0.19, 0.25)],
    "rubber": [(0.69, 0.71, 0.73), (0.72, 0.61, 0.38), (0.60, 0.29, 0.25), (0.12, 0.13, 0.14)],
    "glass": [(0.85, 0.92, 0.93), (0.90, 0.74, 0.39), (0.80, 0.47, 0.35), (0.25, 0.35, 0.31)],
    "stone": [(0.71, 0.72, 0.73), (0.70, 0.57, 0.37), (0.62, 0.36, 0.30), (0.22, 0.24, 0.25)],
}
CANDIDATES = {
    "metal": [dict(type="Metal", metallic=1., roughness=.15, opacity=1., ior=1.5),
              dict(type="Metal", metallic=1., roughness=.35, opacity=1., ior=1.5),
              dict(type="Metal", metallic=1., roughness=.30, opacity=1., ior=1.5)],
    "wood": [dict(type="Rough", metallic=0., roughness=.80, opacity=1., ior=1.5),
             dict(type="Rough", metallic=0., roughness=.65, opacity=1., ior=1.5),
             dict(type="Rough", metallic=0., roughness=.70, opacity=1., ior=1.5)],
    "plastic": [dict(type="Plastic", metallic=0., roughness=.25, opacity=1., ior=1.46),
                dict(type="Plastic", metallic=0., roughness=.45, opacity=1., ior=1.46)],
    "rubber": [dict(type="Rough", metallic=0., roughness=1., opacity=1., ior=1.5),
               dict(type="Rough", metallic=0., roughness=.90, opacity=1., ior=1.5),
               dict(type="Rough", metallic=0., roughness=1., opacity=1., ior=1.5)],
    "glass": [dict(type="Glass", metallic=0., roughness=.04, opacity=.25, ior=1.52),
              dict(type="Glass", metallic=0., roughness=.08, opacity=.45, ior=1.52)],
    "stone": [dict(type="Rough", metallic=0., roughness=.95, opacity=1., ior=1.5),
              dict(type="Rough", metallic=0., roughness=.55, opacity=1., ior=1.5),
              dict(type="Rough", metallic=0., roughness=.90, opacity=1., ior=1.5)],
}
PATTERNS = {"metal": ["brushed_fine", "brushed_broad", "coarse_brushed_albedo"], "wood": ["straight_grain", "knotted_grain", "coarse_knot_grain"],
            "plastic": ["smooth", "subtle_mold"], "rubber": ["fine_grain", "pores", "coarse_irregular_pores"],
            "glass": ["uniform_tint", "uniform_tint"], "stone": ["granite", "marble", "coarse_mineral_patches"]}


METAL_BRIGHT_PALETTE = [(0.92, 0.94, 0.96), (0.95, 0.75, 0.35), (0.92, 0.52, 0.38), (0.52, 0.56, 0.60)]
for roughness in (.45, .55, .70):
    CANDIDATES["metal"].append(dict(type="Metal", metallic=1., roughness=roughness, opacity=1., ior=1.5))
    PATTERNS["metal"].append("enhanced_brushed_reflectance")


def candidate_color(material, family, candidate):
    palette = METAL_BRIGHT_PALETTE if material == "metal" and candidate >= 3 else PALETTE[material]
    return palette[FAMILIES.index(family)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def texture_array(material, family, candidate, seed=20261109, size=512):
    """All families reuse the same stochastic pattern, varying only color."""
    idx = MATERIALS.index(material)
    rng = np.random.default_rng(np.random.SeedSequence([seed, idx, candidate]))
    y, x = np.mgrid[0:size, 0:size].astype(np.float64) / size
    noise = rng.normal(0., 1., (size, size))
    field = np.zeros((size, size))
    if material == "metal":
        streak = rng.normal(0., 1., (size, 1))
        field = (.018 if candidate == 0 else .035) * streak + .004 * noise
        if candidate >= 2:
            brush = rng.normal(0.,1.,(17,4)).astype(np.float32)
            brush = np.asarray(Image.fromarray(brush).resize((size,size),Image.Resampling.BICUBIC))
            field = .20*np.tanh(1.8*brush) + .018*streak + .004*noise
    elif material == "wood":
        bend = .035 * np.sin(2 * np.pi * y) + .018 * np.sin(6 * np.pi * y)
        if candidate:
            bend += .14 * np.exp(-((y - .52) / .19) ** 2) * np.sin(2 * np.pi * x)
        phase = 2 * np.pi * (13 * (x + bend) + .20 * np.sin(2 * np.pi * y))
        grain = np.sin(phase) + .35 * np.sin(2.8 * phase)
        dark_fiber = np.maximum(np.sin(phase), 0.) ** 12
        field = .10 * grain - .09 * dark_fiber + .010 * noise
        if candidate == 2:
            knot = np.exp(-(((x-.54)/.24)**2 + ((y-.50)/.42)**2))
            bend = .055 * np.sin(2*np.pi*y) + .18 * knot
            phase = 2*np.pi*(4.1*(x+bend) + .10*np.sin(2*np.pi*y))
            ring = np.sin(2*np.pi*6*np.sqrt((x-.54)**2 + (.32*(y-.50))**2))
            grain = .30*np.sin(phase) - .42*np.maximum(np.sin(phase+.7),0.)**4
            field = (1.-.75*knot)*grain + .75*knot*(.26*ring-.46*np.maximum(ring,0.)**3)
            field += .08*np.sin(2*np.pi*(1.1*x+.15*y)) + .008*noise
    elif material == "plastic":
        field = (.001 if candidate == 0 else .008) * noise
    elif material == "rubber":
        field = (.022 if candidate == 0 else .045) * noise
        if candidate:
            field -= .09 * (rng.random((size, size)) > .97)
        if candidate == 2:
            pores = np.zeros_like(field)
            for _ in range(105):
                cx,cy = rng.uniform(0.,1.,2)
                radius = rng.uniform(.014,.037)
                aspect = rng.uniform(.7,1.35)
                distance = ((x-cx)/radius)**2 + ((y-cy)/(radius*aspect))**2
                pores = np.maximum(pores,np.exp(-1.8*distance))
            grain = rng.normal(0.,1.,(19,19)).astype(np.float32)
            grain = np.asarray(Image.fromarray(grain).resize((size,size),Image.Resampling.BICUBIC))
            field = .11*np.tanh(1.4*grain) - .62*pores + .012*noise
    elif material == "stone":
        coarse = np.zeros_like(field)
        for freq, amp in [(3, .07), (9, .04), (23, .025)]:
            angle, phase = rng.uniform(0, 2 * np.pi, 2)
            coarse += amp * np.sin(2 * np.pi * freq * (x * np.cos(angle) + y * np.sin(angle)) + phase)
        if candidate == 0:
            grains = np.sin(2 * np.pi * (39 * x + 7 * y)) * np.sin(2 * np.pi * (11 * x - 33 * y))
            field = coarse + .16 * (grains > .50) - .13 * (grains < -.50) + .018 * noise
        else:
            wave = np.sin(2 * np.pi * (4.0 * x + 1.1 * y + .13 * np.sin(2 * np.pi * y)))
            field = .25 * coarse - .24 * np.exp(-(wave / .14) ** 2) + .012 * noise
        if candidate == 2:
            def mineral_noise(cells):
                grid = rng.normal(0.,1.,(cells,cells)).astype(np.float32)
                return np.asarray(Image.fromarray(grid).resize((size,size), Image.Resampling.BICUBIC))
            mineral, crystal = mineral_noise(7), mineral_noise(23)
            field = .36*np.tanh(1.8*mineral) + .25*np.tanh(3.*crystal) + .012*noise
    color = np.asarray(candidate_color(material, family, candidate))
    return np.uint8(np.round(np.clip(color[None, None, :] * (1. + field[:, :, None]), 0., 1.) * 255))


def _write_obj(path, faces):
    """Faces contain (position, uv) vertices, with deliberate seams per face."""
    lines = ["# GMAT visual mesh only; use Genesis primitive for collision"]
    triangles = []
    offset = 0
    for face in faces:
        for pos, uv in face:
            lines.append("v " + " ".join(format(float(v), ".17g") for v in pos))
            lines.append("vt " + " ".join(format(float(v), ".17g") for v in uv))
        for k in range(1, len(face) - 1):
            triangles.append((offset + 1, offset + k + 1, offset + k + 2))
        offset += len(face)
    for tri in triangles:
        lines.append("f " + " ".join(f"{i}/{i}" for i in tri))
    Path(path).write_text("\n".join(lines) + "\n")


def write_meshes(asset_root, sections=128):
    root = Path(asset_root)
    root.mkdir(parents=True, exist_ok=True)
    h = .225
    box_quads = [
        [(h,-h,-h),(h,h,-h),(h,h,h),(h,-h,h)],
        [(-h,h,-h),(-h,-h,-h),(-h,-h,h),(-h,h,h)],
        [(h,h,-h),(-h,h,-h),(-h,h,h),(h,h,h)],
        [(-h,-h,-h),(h,-h,-h),(h,-h,h),(-h,-h,h)],
        [(-h,-h,h),(h,-h,h),(h,h,h),(-h,h,h)],
        [(-h,h,-h),(h,h,-h),(h,-h,-h),(-h,-h,-h)],
    ]
    uv = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    box = root / "box_045_uv.obj"
    _write_obj(box, [[(p, t) for p, t in zip(quad, uv)] for quad in box_quads])
    radius = .45 / math.sqrt(math.pi)
    faces = []
    for i in range(sections):
        a, b = i * 2 * math.pi / sections, (i + 1) * 2 * math.pi / sections
        p, q = (radius * math.cos(a), radius * math.sin(a)), (radius * math.cos(b), radius * math.sin(b))
        faces.append([((*p, -h), (i / sections, 0.)), ((*q, -h), ((i+1)/sections, 0.)),
                      ((*q, h), ((i+1)/sections, 1.)), ((*p, h), (i/sections, 1.))])
        puv = (.5 + .5 * math.cos(a), .5 + .5 * math.sin(a))
        quv = (.5 + .5 * math.cos(b), .5 + .5 * math.sin(b))
        faces.append([((0.,0.,h),(.5,.5)), ((*p,h),puv), ((*q,h),quv)])
        faces.append([((0.,0.,-h),(.5,.5)), ((*q,-h),quv), ((*p,-h),puv)])
    cylinder = root / "cylinder_equalvolume_uv.obj"
    _write_obj(cylinder, faces)
    return {"box": box, "cylinder": cylinder}


def generate_assets(texture_root, asset_root, seed=20261109, size=512):
    texture_root, asset_root = Path(texture_root), Path(asset_root)
    texture_root.mkdir(parents=True, exist_ok=True)
    meshes = write_meshes(asset_root)
    records = []
    for material in MATERIALS:
        for candidate in range(len(CANDIDATES[material])):
            for family in FAMILIES:
                path = texture_root / f"{material}_c{candidate}_{family}.png"
                Image.fromarray(texture_array(material, family, candidate, seed, size)).save(path)
                records.append(dict(file=path.name, sha256=sha256(path), material=material,
                                    candidate_id=f"c{candidate}", color_family=family,
                                    color_rgb=candidate_color(material, family, candidate),
                                    surface=CANDIDATES[material][candidate],
                                    pattern=PATTERNS[material][candidate], seed=seed, size=[size,size]))
    manifest = dict(schema_version=1, seed=seed, texture_color_mode="final_rgb_no_extra_tint", textures=records,
                    meshes=[dict(file=p.name, shape=s, sha256=sha256(p), collision="unchanged_primitive",
                                 size=[.45,.45,.45] if s == "box" else None,
                                 radius=.45/math.sqrt(math.pi) if s == "cylinder" else None,
                                 height=.45, sections=128 if s == "cylinder" else None) for s,p in meshes.items()])
    (texture_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (asset_root / "manifest.json").write_text(json.dumps(manifest["meshes"], indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture-root", type=Path, default=Path(__file__).parent / "textures")
    parser.add_argument("--asset-root", type=Path, default=Path(__file__).parent / "assets")
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    manifest = generate_assets(args.texture_root, args.asset_root, args.seed, args.size)
    print(json.dumps(dict(textures=len(manifest["textures"]), meshes=len(manifest["meshes"]), seed=args.seed)))


if __name__ == "__main__":
    main()
