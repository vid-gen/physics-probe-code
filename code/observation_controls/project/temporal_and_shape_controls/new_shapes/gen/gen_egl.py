"""Wrapper: pick the EGL device that is the GPU this task was given (CUDA_VISIBLE_DEVICES -> PCI bus id via nvidia-smi ->
/sys/class/drm/cardN/device -> EGL device whose DRM file is /dev/dri/cardN), export EGL_DEVICE_ID, then run generate_shape.py
unchanged.  Reason: on <node> Genesis' default EGL device loop aborted (signal 6) while <node> worked with the default.
usage: python gen_egl.py <generate_shape.py args...>
"""
import ctypes
import os
import runpy
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
HERE = Path(__file__).resolve().parent


def bus_of_visible():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,pci.bus_id', '--format=csv,noheader'], capture_output=True, text=True).stdout
    lines = [l.split(',') for l in out.strip().splitlines()]
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    for idx, bus in lines:
        if idx.strip() == cvd.strip():
            return bus.strip().lower()
    return lines[int(cvd)][1].strip().lower() if cvd.isdigit() and int(cvd) < len(lines) else None


def main():
    if 'EGL_DEVICE_ID' not in os.environ:
        from genesis.ext.pyrender.platforms import egl as E
        bus = bus_of_visible()
        devs = E.query_devices()
        pick = None
        for i, d in enumerate(devs):
            try:
                f = d.name
            except Exception as e:
                f = None
            pci = None
            if f:
                try:
                    pci = os.path.basename(os.path.realpath(f'/sys/class/drm/{os.path.basename(f)}/device')).lower()
                except Exception:
                    pass
            print(f'[gen_egl] egl {i}: drm={f} pci={pci}', flush=True)
            if pci and bus and pci.endswith(bus[-12:].lower()) and pick is None:
                pick = i
        print(f'[gen_egl] visible bus={bus} -> EGL_DEVICE_ID={pick}', flush=True)
        if pick is not None:
            os.environ['EGL_DEVICE_ID'] = str(pick)
    sys.argv = [str(HERE / 'generate_shape.py')] + sys.argv[1:]
    runpy.run_path(str(HERE / 'generate_shape.py'), run_name='__main__')


if __name__ == '__main__':
    main()
