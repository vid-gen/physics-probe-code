"""Read-only temperature guard, independent of CUDA initialization and masking."""
from __future__ import annotations

import json
import os
import subprocess
import time
import uuid


def normalize_gpu_uuid(device_uuid):
    """Convert PyTorch's bare UUID (or an already prefixed UUID) to NVML form."""
    value = str(device_uuid).strip()
    if value[:4].lower() == 'gpu-':
        value = value[4:]
    return 'GPU-' + str(uuid.UUID(value))


def temperature_guard(device_uuid):
    """Log temperature and cool for 60 s at >=85 C; fail visibly on bad queries."""
    gpu_uuid = None
    try:
        gpu_uuid = normalize_gpu_uuid(device_uuid)
        result = subprocess.run(
            ['nvidia-smi', '-i', gpu_uuid, '--query-gpu=uuid,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10)
        if result.returncode:
            raise RuntimeError(f'nvidia-smi exit={result.returncode}: '
                               f'{result.stderr.strip() or result.stdout.strip()}')
        fields = result.stdout.strip().split(',')
        if len(fields) != 2 or normalize_gpu_uuid(fields[0]) != gpu_uuid:
            raise ValueError(f'unexpected device/temperature response: {result.stdout!r}')
        temperature = int(fields[1].strip())
        if not 0 <= temperature <= 150:
            raise ValueError(f'invalid GPU temperature: {temperature}')
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        print(json.dumps(dict(event='GPU_TEMPERATURE_ERROR', gpu_uuid=gpu_uuid,
                              device_uuid=str(device_uuid), error=str(exc))), flush=True)
        raise RuntimeError('GPU temperature query failed at clip boundary') from exc
    print(json.dumps(dict(event='GPU_TEMPERATURE', gpu_uuid=gpu_uuid,
                          temperature=temperature)), flush=True)
    if temperature >= int(os.environ.get("THERMAL_PAUSE_C", "85")):
        print(f'HOT_GPU gpu_uuid={gpu_uuid} temperature={temperature} sleep=60', flush=True)
        time.sleep(60)
    return temperature
