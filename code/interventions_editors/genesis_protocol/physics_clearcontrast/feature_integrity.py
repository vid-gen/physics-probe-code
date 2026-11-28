"""Provenance check of feature caches; identical file names are not taken as proof that the video or model is unchanged."""
import hashlib
import json
from pathlib import Path


def stream_sha(path):
    """Block-wise SHA256 of large checkpoints, without reading multi-GB files into memory at once."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


_VERIFIED = {}


def verified_video(episode):
    episode = Path(episode)
    meta = json.loads((episode / 'complete.json').read_text())
    video = episode / 'video.npz'
    stat = video.stat()
    cache_key = (str(video), stat.st_size, stat.st_mtime_ns)
    if cache_key not in _VERIFIED:
        _VERIFIED[cache_key] = stream_sha(video)
    actual = _VERIFIED[cache_key]
    return meta, actual
