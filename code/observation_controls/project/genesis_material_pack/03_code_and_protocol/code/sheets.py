#!/usr/bin/env python3
"""Bounded-memory PNG contact sheets for material candidate and trial review.

A plan row describes one simulation and its cameras, as in gen_material.py.
Missing required inputs fail unless --allow-incomplete is explicit. In that mode
missing cells are marked red and listed in sheets_manifest.json. Never renders.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_material import MATERIALS, cameras, episode_dir, load_plan

BG = '#eeeeee'
FONT_PATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
try:
    FONT = ImageFont.truetype(FONT_PATH, 15)
    SMALL = ImageFont.truetype(FONT_PATH, 12)
    TITLE = ImageFont.truetype(FONT_PATH, 22)
except OSError:
    FONT = SMALL = TITLE = ImageFont.load_default()


def family(value):
    found = re.search(r'\d+', str(value))
    return 'F' + found.group() if found else str(value)


def entries(rows):
    return [dict(row=r, cam=c) for r in rows for c in cameras(r)]


def choose(items, material, fam=None, view=None):
    for item in items:
        row, cam = item['row'], item['cam']
        if row.get('material') != material:
            continue
        if fam is not None and family(row.get('color_family')) != fam:
            continue
        if view is not None:
            if view in ('box', 'cylinder'):
                shape = str(row.get('shape', row.get('geometry', ''))).lower()
                if str(row.get('design')).upper() != 'B' or shape not in (view, 'cube' if view == 'box' else view):
                    continue
            elif str(row.get('design')).upper() != 'A' or cam.get('camera') != view:
                continue
        return item
    return None


class Sheets:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.missing = set()
        self.outputs = []

    def missing_image(self, key, size):
        self.missing.add(key)
        if not self.args.allow_incomplete:
            raise FileNotFoundError(key)
        im = Image.new('RGB', size, '#ffe5e5')
        dr = ImageDraw.Draw(im)
        dr.multiline_text((8, 8), '\n'.join(textwrap.wrap('MISSING ' + key, max(10, size[0] // 8)))[:700], font=SMALL, fill='#a00000')
        return im

    @lru_cache(maxsize=64)
    def frame(self, path, frame):
        with np.load(path, allow_pickle=False) as video:
            rgb = video['rgb'][frame].copy()
            mask = video['target_mask'][frame].copy()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2]:
            raise ValueError('invalid RGB/mask frame shape: ' + path)
        return rgb, mask

    def picture(self, item, data, frame=16, size=(320, 320), crop=False, overlay=False):
        if item is None:
            return self.missing_image('no matching plan entry', size)
        path = episode_dir(data, item['cam']) / 'video.npz'
        try:
            rgb, mask = self.frame(str(path), frame)
        except (OSError, KeyError, IndexError, ValueError) as exc:
            return self.missing_image('%s frame%d (%s)' % (path, frame, exc), size)
        if overlay:
            rgb = rgb.copy()
            hit = mask != 0
            rgb[hit] = (.5 * rgb[hit] + .5 * np.array([255, 20, 180])).astype(np.uint8)
            inner = hit.copy()
            inner[1:] &= hit[:-1]
            inner[:-1] &= hit[1:]
            inner[:, 1:] &= hit[:, :-1]
            inner[:, :-1] &= hit[:, 1:]
            rgb[hit & ~inner] = [255, 255, 0]
        image = Image.fromarray(rgb)
        if crop:
            yy, xx = np.nonzero(mask)
            if len(xx):
                cx, cy = (int(xx.min()) + int(xx.max())) // 2, (int(yy.min()) + int(yy.max())) // 2
            else:
                return self.missing_image(str(path) + ' empty target_mask frame%d' % frame, size)
            side = self.args.crop_size
            image = image.crop((cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side))
        return image.resize(size, Image.Resampling.LANCZOS)

    def canvas(self, title, cols, rows, cell_w, cell_h, headers):
        width = cols * cell_w + 24
        if width > 2000:
            raise ValueError('sheet width exceeds 2000: ' + str(width))
        image = Image.new('RGB', (width, 76 + rows * cell_h), BG)
        draw = ImageDraw.Draw(image)
        draw.text((12, 8), title, fill='black', font=TITLE)
        for i, header in enumerate(headers):
            draw.text((12 + i * cell_w, 43), header, fill='black', font=FONT)
        return image

    def label(self, image, xy, text, width=60):
        lines = []
        for line in str(text).split('\n'):
            lines.extend(textwrap.wrap(line, width) or [''])
        ImageDraw.Draw(image).multiline_text(xy, '\n'.join(lines), font=SMALL, fill='black', spacing=2)

    def save(self, image, name):
        if image.width > 2000 or len(self.outputs) >= 12:
            raise ValueError('sheet count/width acceptance limit exceeded')
        image.save(self.out / name)
        self.outputs.append({'file': name, 'width': image.width, 'height': image.height})

    def candidates(self, items, data):
        for material in MATERIALS:
            own = [e for e in items if e['row'].get('material') == material]
            ids = sorted({str(e['row'].get('candidate_id', 'default')) for e in own})
            if len(ids) < 2:
                self.missing.add('material %s requires >=2 candidates, found %d' % (material, len(ids)))
                if not self.args.allow_incomplete:
                    raise ValueError('material %s requires >=2 candidates, found %d' % (material, len(ids)))
            if not ids:
                if not self.args.allow_incomplete:
                    raise ValueError('no candidates for ' + material)
                continue
            cell_w, cell_h = 480, 410
            image = self.canvas('Candidate surfaces: ' + material + ' | frame16 crop160 x2 + full', 4, len(ids), cell_w, cell_h, ['F0 neutral', 'F1 warm', 'F2 red/brown', 'F3 dark'])
            for y, candidate_id in enumerate(ids):
                for x in range(4):
                    item = next((e for e in own if str(e['row'].get('candidate_id', 'default')) == candidate_id and family(e['row'].get('color_family')) == 'F%d' % x), None)
                    left, top = 12 + x * cell_w, 76 + y * cell_h
                    image.paste(self.picture(item, data, crop=True), (left, top))
                    image.paste(self.picture(item, data, size=(128, 128)), (left + 328, top))
                    row = item['row'] if item else {}
                    surface = row.get('surface', {})
                    params = ', '.join('%s=%s' % (k, surface[k]) for k in ('type', 'metallic', 'roughness', 'opacity', 'ior') if k in surface)
                    self.label(image, (left, top + 326), candidate_id + '\n' + params, 61)
                    self.label(image, (left + 328, top + 140), 'full frame\nf16\n' + str(row.get('color_family', '')), 17)
            self.save(image, 'candidates_' + material + '.png')

    def classes(self, items, data):
        cw, ch = 336, 358
        image = self.canvas('Final surfaces by color family | frame16 target crop160 x2', 4, 6, cw, ch, ['F0 neutral', 'F1 warm', 'F2 red/brown', 'F3 dark'])
        for y, material in enumerate(MATERIALS):
            for x in range(4):
                item = choose(items, material, 'F%d' % x, 'camera_a')
                left, top = 12 + x * cw, 76 + y * ch
                image.paste(self.picture(item, data, crop=True), (left, top))
                self.label(image, (left, top + 322), material + ' | ' + str(item['row'].get('candidate_id', 'final') if item else 'missing'))
        self.save(image, 'classes_by_family.png')

    def views(self, items, data):
        views = ['camera_a', 'yaw35', 'elev15', 'box', 'cylinder']
        cw, ch = 272, 288
        families = self.args.view_families.split(',')
        if len(families) != 2:
            raise ValueError('--view-families must select exactly two families')
        image = self.canvas('Camera and shape comparison | full frame16', 5, 12, cw, ch, ['A camera_a', 'A yaw35', 'A elev15', 'B box', 'B cylinder'])
        for y, (fam, material) in enumerate((f, m) for f in families for m in MATERIALS):
            for x, view in enumerate(views):
                left, top = 12 + x * cw, 76 + y * ch
                image.paste(self.picture(choose(items, material, family(fam), view), data, size=(256, 256)), (left, top))
                self.label(image, (left, top + 258), '%s %s' % (family(fam), material))
        self.save(image, 'views_shapes.png')

    def motion(self, items, data):
        frames = [0, 8, 16, 24, 32, 64]
        cw, ch = 208, 234
        fam = family(self.args.motion_family)
        image = self.canvas('Motion | A camera_a ' + fam + ' | full frames', 6, 6, cw, ch, ['frame%d' % f for f in frames])
        for y, material in enumerate(MATERIALS):
            item = choose(items, material, fam, 'camera_a')
            for x, frame in enumerate(frames):
                left, top = 12 + x * cw, 76 + y * ch
                image.paste(self.picture(item, data, frame, (192, 192)), (left, top))
                friction = item['row'].get('friction') if item else None
                self.label(image, (left, top + 194), material + '\nfriction=' + ('%.4f' % friction if isinstance(friction, (int, float)) else str(friction)))
        self.save(image, 'motion.png')

    def masks(self, items, data):
        selected = [(m, f) for m in ('glass', 'metal') for f in ('F0', 'F3')]
        cw, ch = 272, 302
        image = self.canvas('Segmentation | magenta mask + yellow boundary', 4, 4, cw, ch, ['RGB frame0', 'overlay frame0', 'RGB frame32', 'overlay frame32'])
        for y, (material, fam) in enumerate(selected):
            item = choose(items, material, fam, 'camera_a')
            for x, (frame, overlay) in enumerate([(0, False), (0, True), (32, False), (32, True)]):
                left, top = 12 + x * cw, 76 + y * ch
                image.paste(self.picture(item, data, frame, (256, 256), overlay=overlay), (left, top))
                self.label(image, (left, top + 258), material + ' ' + fam)
        self.save(image, 'masks.png')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--candidates-plan')
    p.add_argument('--candidates-data')
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--all', action='store_true', help='use every row, instead of marked trials')
    p.add_argument('--crop-size', type=int, default=160)
    p.add_argument('--view-families', default='F0,F3')
    p.add_argument('--motion-family', default='F0')
    p.add_argument('--candidates-only', action='store_true')
    args = p.parse_args()
    if args.crop_size <= 0:
        p.error('--crop-size must be positive')
    sheets = Sheets(args)
    if args.candidates_plan:
        candidate_entries = entries(load_plan(args.candidates_plan, all_rows=True))
        sheets.candidates(candidate_entries, args.candidates_data or args.data)
    elif args.candidates_only:
        sheets.candidates(entries(load_plan(args.plan, all_rows=True)), args.candidates_data or args.data)
    if not args.candidates_only:
        items = entries(load_plan(args.plan, args.all))
        sheets.classes(items, args.data)
        sheets.views(items, args.data)
        sheets.motion(items, args.data)
        sheets.masks(items, args.data)
    manifest = dict(sheets=sheets.outputs, total=len(sheets.outputs), incomplete=bool(sheets.missing), missing=sorted(sheets.missing), plan=str(Path(args.plan).resolve()), candidates_plan=args.candidates_plan)
    (sheets.out / 'sheets_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
