"""Remote EGL inventory and SAFE context probe (no dataset rendering).

Enumerates metadata for all EGL/NVML devices, but creates contexts ONLY for
CUDA-visible devices positively matched by UUID+PCI, and optionally for an EGL
software device identified by EGL_MESA_device_software. Never tries an unknown
hardware device or the default fallback list. Coordinator submits this script.
"""
import argparse
import ctypes
import re
import uuid as uuid_module
import xml.etree.ElementTree as ET
import json
import os
from pathlib import Path
import socket
import subprocess
import time

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('LP_NUM_THREADS', '2')


def normalize_pci(value):
    parts = str(value).strip().lower().split(':')
    return ':'.join([parts[0][-4:]] + parts[1:]) if len(parts) == 3 else str(value).lower()


def _nvml_inventory_native():
    """Read-only device identity + ONLY own-PID process samples."""
    import pynvml as nv
    nv.nvmlInit()
    rows = []
    try:
        for index in range(nv.nvmlDeviceGetCount()):
            handle = nv.nvmlDeviceGetHandleByIndex(index)
            uuid = nv.nvmlDeviceGetUUID(handle)
            pci = nv.nvmlDeviceGetPciInfo(handle).busId
            row = dict(nvml_index=index, uuid=uuid.decode() if isinstance(uuid, bytes) else uuid,
                       pci=normalize_pci(pci.decode() if isinstance(pci, bytes) else pci),
                       own_compute=[], own_graphics=[])
            for kind, fn in [('compute', nv.nvmlDeviceGetComputeRunningProcesses),
                             ('graphics', nv.nvmlDeviceGetGraphicsRunningProcesses)]:
                try:
                    for proc in fn(handle):
                        if proc.pid == os.getpid():
                            row['own_' + kind].append(dict(pid=proc.pid, used_gpu_memory_bytes=proc.usedGpuMemory))
                except nv.NVMLError as exc:
                    row[kind + '_error'] = str(exc)
            rows.append(row)
    finally:
        nv.nvmlShutdown()
    return rows


def normalize_uuid(value):
    return str(value).strip().lower().removeprefix('gpu-')


def _nvidia_smi_xml_inventory():
    proc = subprocess.run(['nvidia-smi', '-q', '-x'], capture_output=True, text=True, timeout=10)
    if proc.returncode:
        raise RuntimeError('nvidia-smi XML failed: ' + proc.stderr[:200])
    root = ET.fromstring(proc.stdout)
    rows = []
    for index, gpu in enumerate(root.findall('gpu')):
        row = dict(nvml_index=index, uuid=gpu.findtext('uuid'),
                   pci=normalize_pci(gpu.findtext('pci/pci_bus_id') or gpu.get('id')),
                   own_compute=[], own_graphics=[], measurement_source='nvidia-smi -q -x')
        for process in gpu.findall('processes/process_info'):
            if process.findtext('pid') != str(os.getpid()):
                continue
            kind = (process.findtext('type') or '').upper()
            value = process.findtext('used_memory') or 'N/A'
            match = re.fullmatch(r'([0-9.]+)\s*(KiB|MiB|GiB|B)', value.strip())
            memory = int(float(match[1]) * {'B':1,'KiB':2**10,'MiB':2**20,'GiB':2**30}[match[2]]) if match else 2**64-1
            info = dict(pid=os.getpid(), used_gpu_memory_bytes=memory, process_type=kind)
            if 'C' in kind:
                row['own_compute'].append(info.copy())
            if 'G' in kind:
                row['own_graphics'].append(info.copy())
        rows.append(row)
    return rows


def nvml_inventory():
    """NVML where installed; nvidia-smi's NVML-backed XML otherwise. Own PID only."""
    try:
        return _nvml_inventory_native()
    except Exception:
        return _nvidia_smi_xml_inventory()


def egl_cuda_identity(E, device, extensions):
    """Read EGL_NV_device_cuda metadata without making any context current."""
    if 'EGL_NV_device_cuda' not in extensions.split():
        return {}
    address = E.egl.eglGetProcAddress('eglQueryDeviceAttribEXT')
    if not address:
        return {'error': 'eglQueryDeviceAttribEXT unavailable'}
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_ssize_t))(address)
    value = ctypes.c_ssize_t()
    if not query(ctypes.cast(device._display, ctypes.c_void_p), 0x323A, ctypes.byref(value)):
        return {'error': 'EGL_CUDA_DEVICE_NV query returned false'}
    result = {'cuda_device_attribute': value.value}
    try:
        cuda = ctypes.CDLL('libcuda.so.1')
        if cuda.cuInit(0):
            raise RuntimeError('cuInit failed')
        raw_uuid = (ctypes.c_ubyte * 16)()
        get_uuid = getattr(cuda, 'cuDeviceGetUuid_v2', cuda.cuDeviceGetUuid)
        if get_uuid(ctypes.byref(raw_uuid), ctypes.c_int(value.value)):
            raise RuntimeError('cuDeviceGetUuid failed')
        result['uuid'] = str(uuid_module.UUID(bytes=bytes(raw_uuid)))
        pci = ctypes.create_string_buffer(32)
        if not cuda.cuDeviceGetPCIBusId(pci, len(pci), ctypes.c_int(value.value)):
            result['pci'] = normalize_pci(pci.value.decode())
    except Exception as exc:
        result['error'] = repr(exc)
    return result


def bind_egl_to_current_cuda():
    """Choose native NVIDIA EGL by exact current-CUDA UUID, with NO fallback.

    Queries device metadata only. EGLPlatform creates the selected context later.
    Existing EGL_DEVICE_ID is accepted only if it names that verified native GPU.
    """
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('EGL_BINDING_FAILED: queue CUDA_VISIBLE_DEVICES is required')
    import torch
    from genesis.ext.pyrender.platforms import egl as E
    logical_index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(logical_index)
    target_uuid = normalize_uuid(getattr(properties, 'uuid', ''))
    if not target_uuid:
        raise RuntimeError('EGL_BINDING_FAILED: current CUDA UUID unavailable')
    matches, inspected = [], []
    for index, device in enumerate(E.query_devices()):
        extension_bytes = E._eglQueryDeviceStringEXT(device._display, 0x3055)
        extensions = extension_bytes.decode() if extension_bytes else ''
        identity = egl_cuda_identity(E, device, extensions)
        row = dict(egl_index=index, drm=device.name, cuda_identity=identity)
        inspected.append(row)
        if ('EGL_NV_device_cuda' in extensions.split() and not identity.get('error')
                and normalize_uuid(identity.get('uuid', '')) == target_uuid):
            matches.append(row)
    if len(matches) != 1:
        raise RuntimeError('EGL_BINDING_FAILED: expected one native NVIDIA EGL device for CUDA UUID '
                           + target_uuid + '; matches=' + json.dumps(matches)
                           + '; inspected=' + json.dumps(inspected))
    chosen = matches[0]
    requested = os.environ.get('EGL_DEVICE_ID')
    if requested is not None:
        try:
            requested_index = int(requested)
        except ValueError as exc:
            raise RuntimeError('EGL_BINDING_FAILED: invalid explicit EGL_DEVICE_ID=' + requested) from exc
        if requested_index != chosen['egl_index']:
            raise RuntimeError('EGL_BINDING_FAILED: explicit EGL_DEVICE_ID=' + requested
                               + ' does not match verified native EGL index=' + str(chosen['egl_index']))
    os.environ['EGL_DEVICE_ID'] = str(chosen['egl_index'])
    return dict(method='EGL_NV_device_cuda handle -> CUDA UUID exact match',
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                cuda_logical_index=logical_index, cuda_uuid=target_uuid, cuda_name=properties.name,
                selected_egl_index=chosen['egl_index'], selected_egl_identity=chosen['cuda_identity'],
                selected_egl_drm=chosen['drm'], inherited_EGL_DEVICE_ID=requested,
                unknown_or_software_fallback=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--contexts', action='store_true', help='Try positively matched allocated hardware contexts only')
    ap.add_argument('--software-context', action='store_true', help='Also probe EGL_MESA_device_software')
    a = ap.parse_args()
    if socket.gethostname().split('.')[0] != os.environ.get('RUN_NODE', socket.gethostname().split('.')[0]):
        raise SystemExit('NOT_<node>: no Genesis/OpenGL import permitted here')
    import torch
    torch.set_num_threads(2)
    result = dict(host=socket.gethostname(), pid=os.getpid(),
                  CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  inherited_EGL_DEVICE_ID=os.environ.get('EGL_DEVICE_ID'), visible_cuda=[], egl=[])
    if not result['CUDA_VISIBLE_DEVICES']:
        raise SystemExit('CUDA_VISIBLE_DEVICES required from assigned queue task')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        result['visible_cuda'].append(dict(logical_index=i, name=props.name, uuid=str(getattr(props, 'uuid', ''))))
    try:
        result['nvml_before'] = nvml_inventory()
    except Exception as exc:
        result['nvml_error'] = repr(exc)
        result['nvml_before'] = []
    visible_uuid = {normalize_uuid(r['uuid']) for r in result['visible_cuda'] if r['uuid']}
    allocated_pci = {r['pci'] for r in result['nvml_before'] if normalize_uuid(r['uuid']) in visible_uuid}
    result['proven_allocated_pci'] = sorted(allocated_pci)
    import genesis as gs
    gs.init(backend=gs.cpu, logging_level='error')
    from genesis.ext.pyrender.platforms import egl as E
    devices = E.query_devices()
    for index, device in enumerate(devices):
        name = device.name
        pci = None
        if name:
            link = Path('/sys/class/drm') / Path(name).name / 'device'
            if link.exists():
                pci = normalize_pci(link.resolve().name)
        extensions = E._eglQueryDeviceStringEXT(device._display, 0x3055)
        extensions = extensions.decode() if extensions else ''
        software = 'EGL_MESA_device_software' in extensions.split()
        cuda_identity = egl_cuda_identity(E, device, extensions)
        if pci is None and cuda_identity.get('pci'):
            pci = cuda_identity['pci']
        matched = ((pci is not None and pci in allocated_pci) or
                   (cuda_identity.get('uuid') and normalize_uuid(cuda_identity['uuid']) in visible_uuid))
        row = dict(egl_index=index, drm=name, pci=pci, extensions=extensions,
                   is_software=software, matched_allocated_cuda=bool(matched), cuda_identity=cuda_identity)
        result['egl'].append(row)
        allowed = (a.contexts and matched) or (a.software_context and software)
        if not allowed:
            row['context_status'] = 'not_attempted_unmatched_or_not_requested'
            continue
        platform = E.EGLPlatform(16, 16, device_id=index)
        start = time.perf_counter()
        try:
            platform.init_context()
            from OpenGL import GL
            row.update(context_status='ok', renderer=GL.glGetString(GL.GL_RENDERER).decode(),
                       vendor=GL.glGetString(GL.GL_VENDOR).decode(), version=GL.glGetString(GL.GL_VERSION).decode())
            try:
                row['nvml_with_context'] = nvml_inventory()
            except Exception as exc:
                row['nvml_error'] = repr(exc)
        except Exception as exc:
            row.update(context_status='failed', error=repr(exc))
        finally:
            row['context_seconds'] = time.perf_counter() - start
            platform.delete_context()
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(result, indent=2))
    result['nvidia_smi_metadata'] = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,name', '--format=csv,noheader'],
        text=True, capture_output=True, timeout=10).stdout
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
