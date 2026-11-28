#!/usr/bin/env python3
"""Archive reproducible code/assets/protocol in a new directory; no rendering."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-code', type=Path, required=True)
    ap.add_argument('--selection', type=Path, required=True)
    ap.add_argument('--renderer-notes', type=Path, required=True)
    ap.add_argument('--metal-choice', type=Path, required=True)
    ap.add_argument('--protocol-dir', type=Path, required=True)
    args = ap.parse_args()
    source = args.source_code.resolve()
    dest = args.protocol_dir.resolve()
    if source == dest or source in dest.parents or dest in source.parents:
        ap.error('Source and archive paths must be disjoint')
    if dest.exists() and any(dest.iterdir()):
        ap.error('Use a new or empty protocol directory to avoid stale files')
    for p in (source / 'gen_material.py', source / 'textures/manifest.json', source / 'assets/manifest.json',
              args.selection, args.renderer_notes, args.metal_choice):
        if not p.is_file():
            ap.error('Missing input: ' + str(p))
    selection = json.loads(args.selection.read_text())
    if set(selection) != {'metal', 'wood', 'plastic', 'rubber', 'glass', 'stone'}:
        ap.error('Selection must contain all six materials')
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, dest / 'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    for source_path, name in ((args.selection, 'selection.json'),
                              (args.renderer_notes, 'renderer_notes.md')):
        shutil.copy2(source_path, dest / name)
    (dest / 'metal2').mkdir()
    shutil.copy2(args.metal_choice, dest / 'metal2/choice.md')
    helper_root = Path(__file__).resolve().parent
    for name in ('reproduce.sh', 'finalize_readme.py', 'archive_protocol.py'):
        shutil.copy2(helper_root / name, dest / name)
    readme = dest / 'code/README.md'
    if readme.exists():
        shutil.copy2(readme, dest / 'code/README_source_history.md')
    readme.write_text(
        '# Genesis material supplement generation\n\n'
        'The release instructions are in `../../00_先读我.txt`. Run `../reproduce.sh` '
        'with prepare, render and audit to regenerate from the archived code and selection. '
        'Rendering uses the explicitly assigned NVIDIA GPU with EGL on <node>.\n\n'
        '`README_source_history.md` preserves the source-stage instructions as historical '
        'provenance; release instructions supersede their resource, selection and authorization notes.\n')
    packages = sorted(({'name': d.metadata.get('Name', ''), 'version': d.version} for d in metadata.distributions()),
                      key=lambda d: d['name'].lower())
    (dest / 'environment_versions.json').write_text(json.dumps(
        {'python': platform.python_version(), 'python_implementation': platform.python_implementation(),
         'platform': platform.platform(), 'executable': sys.executable, 'installed_distributions': packages,
         'note': 'Snapshot of the environment executing archive_protocol.py; run it with the rendering Python.'},
        ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'protocol_dir': str(dest), 'files': sum(p.is_file() for p in dest.rglob('*'))}))


if __name__ == '__main__':
    main()
