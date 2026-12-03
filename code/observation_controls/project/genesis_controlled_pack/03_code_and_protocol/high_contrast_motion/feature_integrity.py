"""特征缓存的来源核对；不因文件名相同就认定视频或模型未变化。"""
import hashlib
import json
from pathlib import Path


def stream_sha(path):
    """大 checkpoint 逐块计算 SHA256，不一次性把数 GB 文件读入内存。"""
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
