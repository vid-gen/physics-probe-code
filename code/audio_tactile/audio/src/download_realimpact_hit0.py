#!/usr/bin/env python
"""RealImpact "first hit point" subset downloader (byte-level resumable, single connection).

Resumable download of the first-hit subset (hit0) of RealImpact.

For every RealImpact object we only need rows 0..599 of
``{name}/preprocessed/deconvolved_0db.npy`` (= the 1st hit point in file order:
10 angles x 4 distances x 15 mics; row = v*600 + a*60 + d*15 + m).  That member is
DEFLATE-compressed inside the zip, so random access is impossible; instead we
download the *prefix* of its compressed stream with one long-lived HTTP Range
request, inflate on the fly, and hang up as soon as 600 full rows are decoded
(about 20 % of the member).

Per object (remote):
  1.1  skip if {OUT}/{name}.done exists
  1.2  Range-read the last 64 KB -> EOCD / central directory; read the local file
       header of the big npy -> data_start.  Cached in {OUT}/raw/{name}.index.json
  1.3  every small member: Range-read, inflate, CRC32 check -> {OUT}/{name}_meta/
  1.4  big npy: compressed bytes appended to {OUT}/raw/{name}.npy.deflate.part
       (flush+fsync every ~16 MB).  Resume = replay the local .part through
       zlib.decompressobj(-15) to rebuild the inflater state, then continue with
       an open-ended Range request from data_start + len(.part).  When enough
       rows are decoded the connection is closed and .part is renamed to
       {name}.npy.deflate (kept, never deleted).
  1.5  {OUT}/{name}_hit0.npy : float32 (600, ncols), bytes identical to original
       rows 0..599 (written as .tmp, then atomic rename)
  1.6  {OUT}/{name}.done (JSON): ncols, vertexID of hit 0, compressed bytes,
       sha256 of the hit0 file, finish time, sanity checks
  1.7  17_IronSkillet: streamed from the local zip with ``zipfile`` (no network,
       no .deflate)

Network: exactly ONE connection at a time (the server answers a 2nd concurrent
connection with 503), objects strictly sequential.  503 / timeouts / resets:
back off 30 s, doubling up to 10 min, retry forever, always resuming from the
current .part length.  An exclusive lock file prevents two instances.

Nothing is ever deleted.

Usage:
  python src/download_realimpact_hit0.py              # all 50 objects
  python src/download_realimpact_hit0.py 10_bowl ...  # only these
"""
import ast
import datetime
import fcntl
import hashlib
import http.client
import json
import logging
import os
import signal
import struct
import sys
import time
import zipfile
import zlib

import numpy as np

HOST = "downloads.cs.stanford.edu"
PORT = 80
URL_PATH = "/viscam/RealImpact/{name}.zip"
REPO = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
NAMES_FILE = f"{REPO}/data/realimpact_object_names.txt"
LOG_PATH = f"{REPO}/outputs/logs/realimpact_hit0.log"
OUT = (os.environ.get("DATA_ROOT", ".") + "/RealImpact/hit0")
RAW = f"{OUT}/raw"
LOCK_PATH = f"{OUT}/.download_realimpact_hit0.lock"
LOCAL_ZIP_DIR = (os.environ.get("DATA_ROOT", ".") + "/RealImpact")
LOCAL_OBJECTS = {"17_IronSkillet"}
BIG_SUFFIX = "/preprocessed/deconvolved_0db.npy"

N_ROWS = 600
N_ROWS_SRC = 3000
TAIL_BYTES = 65536
CHUNK = 1 << 20
REPLAY_CHUNK = 16 << 20
FSYNC_EVERY = 16 << 20
SOCK_TIMEOUT = 60
BACKOFF_START = 30
BACKOFF_MAX = 600
LOG_EVERY_S = 30
REQUEST_GAP_S = 2.5
USER_AGENT = "realimpact-hit0-downloader/1.0 (python http.client; single connection)"

log = logging.getLogger("ri_hit0")


class RetryableError(Exception):
    """Network / server-side condition: back off and retry."""


class FatalObjectError(Exception):
    """This object cannot be processed (bad index, unexpected format...)."""


NET_ERRORS = (OSError, http.client.HTTPException, RetryableError)


def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def setup_logging():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_PATH, mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


def read_names(path=NAMES_FILE):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_bytes_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def crc32_file(path):
    c = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def fsize(path):
    try:
        return os.path.getsize(path)
    except FileNotFoundError:
        return None


def mb(x):
    return x / 1e6


def parse_content_range(v):
    if not v or not v.startswith("bytes "):
        raise RetryableError(f"bad Content-Range header: {v!r}")
    rng, total = v[6:].split("/")
    a, b = rng.split("-")
    return int(a), int(b), (int(total) if total != "*" else None)


class SingleConn:
    """Holds at most ONE HTTP connection; requests are strictly sequential."""

    def __init__(self, host=HOST, port=PORT):
        self.host, self.port = host, port
        self.conn = None
        self.net_bytes = 0
        self.net_active_s = 0.0
        self.last_req_t = None

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def _conn(self):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=SOCK_TIMEOUT)
        return self.conn

    def _pace(self):
        if self.last_req_t is not None:
            gap = time.monotonic() - self.last_req_t
            if gap < REQUEST_GAP_S:
                time.sleep(REQUEST_GAP_S - gap)
        self.last_req_t = time.monotonic()

    def _get(self, path, rng):
        self._pace()
        conn = self._conn()
        conn.request("GET", path, headers={"Range": rng, "User-Agent": USER_AGENT,
                                           "Connection": "keep-alive"})
        resp = conn.getresponse()
        if resp.status != 206:
            status, reason = resp.status, resp.reason
            self.close()
            if status == 416:
                raise FatalObjectError(f"HTTP 416 for Range {rng} on {path}")
            raise RetryableError(f"HTTP {status} {reason} for Range {rng}")
        return resp

    @staticmethod
    def _check_headers(resp, want_start, total, etag):
        a, b, t = parse_content_range(resp.getheader("Content-Range"))
        if want_start is not None and a != want_start:
            raise RetryableError(f"Content-Range start {a} != requested {want_start}")
        if total is not None and t != total:
            raise FatalObjectError(f"remote size changed: {t} != indexed {total}")
        got_etag = resp.getheader("ETag")
        if etag and got_etag and got_etag.strip() != etag.strip():
            raise FatalObjectError(f"remote ETag changed: {got_etag} != indexed {etag}")
        return a, b, t

    def get_range(self, path, start, end, total=None, etag=None):
        """Bytes [start, end] inclusive; start=None means suffix range of `end` bytes."""
        rng = f"bytes=-{end}" if start is None else f"bytes={start}-{end}"
        resp = self._get(path, rng)
        a, b, t = self._check_headers(resp, start, total, etag)
        data = resp.read()
        self.net_bytes += len(data)
        if len(data) != b - a + 1:
            self.close()
            raise RetryableError(f"short body {len(data)} != {b - a + 1}")
        if resp.will_close:
            self.close()
        return data, a, t, resp.getheader("ETag"), resp.getheader("Last-Modified")

    def open_stream(self, path, start, total, etag):
        """Open-ended Range request from `start`; caller reads and then close()s."""
        resp = self._get(path, f"bytes={start}-")
        self._check_headers(resp, start, total, etag)
        return resp

    def with_retry(self, what, fn):
        """Run fn() until it succeeds; exponential back-off on network errors."""
        k = 0
        fast_retry_used = False
        while True:
            reused = self.conn is not None
            try:
                return fn()
            except FatalObjectError:
                self.close()
                raise
            except NET_ERRORS as e:
                self.close()
                stale = isinstance(e, (http.client.RemoteDisconnected, BrokenPipeError,
                                       ConnectionResetError))
                if reused and stale and not fast_retry_used:
                    fast_retry_used = True
                    log.info(f"RETRY {what}: stale keep-alive ({type(e).__name__}); reconnecting now")
                    continue
                wait = min(BACKOFF_MAX, BACKOFF_START * (2 ** k))
                k += 1
                log.warning(f"RETRY {what}: {type(e).__name__}: {e} ; conn={'reused' if reused else 'fresh'} ; "
                            f"sleep {wait}s (attempt {k})")
                time.sleep(wait)


CD_FMT = "<4sHHHHHHIIIHHHHHII"
LFH_FMT = "<4sHHHHHIIIHH"


def _zip64_extra(extra, usize, csize, off):
    i = 0
    while i + 4 <= len(extra):
        hid, hlen = struct.unpack_from("<HH", extra, i)
        body = extra[i + 4:i + 4 + hlen]
        if hid == 0x0001:
            j = 0
            if usize == 0xFFFFFFFF:
                usize = struct.unpack_from("<Q", body, j)[0]
                j += 8
            if csize == 0xFFFFFFFF:
                csize = struct.unpack_from("<Q", body, j)[0]
                j += 8
            if off == 0xFFFFFFFF:
                off = struct.unpack_from("<Q", body, j)[0]
                j += 8
        i += 4 + hlen
    return usize, csize, off


def parse_central_directory(tail, tail_start):
    """Return (cd_offset, cd_size, n_entries) from the zip tail bytes."""
    p = tail.rfind(b"PK\x05\x06")
    if p < 0:
        raise FatalObjectError("EOCD not found in the last 64 KB")
    (_sig, _disk, _cd_disk, _n_this, n_total, cd_size, cd_off,
     _clen) = struct.unpack_from("<4sHHHHIIH", tail, p)
    if n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        q = tail.rfind(b"PK\x06\x07", 0, p)
        if q < 0:
            raise FatalObjectError("ZIP64 EOCD locator not found")
        z64_off = struct.unpack_from("<Q", tail, q + 8)[0]
        r = z64_off - tail_start
        if r < 0 or tail[r:r + 4] != b"PK\x06\x06":
            raise FatalObjectError("ZIP64 EOCD record not inside the tail window")
        n_total, cd_size, cd_off = struct.unpack_from("<QQQ", tail, r + 32)
    return cd_off, cd_size, n_total


def parse_cd_entries(cd, n_total):
    members, i = [], 0
    for _ in range(n_total):
        f = struct.unpack_from(CD_FMT, cd, i)
        if f[0] != b"PK\x01\x02":
            raise FatalObjectError(f"bad central directory signature at +{i}")
        flags, method, crc, csize, usize = f[3], f[4], f[7], f[8], f[9]
        n, m, k, off = f[10], f[11], f[12], f[16]
        fname = cd[i + 46:i + 46 + n].decode("utf-8" if flags & 0x800 else "cp437")
        extra = cd[i + 46 + n:i + 46 + n + m]
        usize, csize, off = _zip64_extra(extra, usize, csize, off)
        members.append(dict(name=fname, method=method, flags=flags, crc=crc,
                            csize=csize, usize=usize, header_offset=off))
        i += 46 + n + m + k
    return members


def parse_local_header(buf, expect_name):
    f = struct.unpack_from(LFH_FMT, buf, 0)
    if f[0] != b"PK\x03\x04":
        raise FatalObjectError("bad local file header signature")
    n, m = f[9], f[10]
    lname = buf[30:30 + n].decode("utf-8", errors="replace")
    if lname != expect_name:
        raise FatalObjectError(f"local header name {lname!r} != {expect_name!r}")
    return 30 + n + m


def build_index(http, name):
    path = URL_PATH.format(name=name)
    tail, tail_start, total, etag, lastmod = http.with_retry(
        f"{name} zip tail", lambda: http.get_range(path, None, TAIL_BYTES))
    cd_off, cd_size, n_total = parse_central_directory(tail, tail_start)
    if cd_off >= tail_start:
        cd = tail[cd_off - tail_start:cd_off - tail_start + cd_size]
    else:
        cd = http.with_retry(f"{name} central directory", lambda: http.get_range(
            path, cd_off, cd_off + cd_size - 1, total, etag))[0]
    members = parse_cd_entries(cd, n_total)
    bigs = [mm for mm in members if mm["name"].endswith(BIG_SUFFIX)]
    if len(bigs) != 1:
        raise FatalObjectError(f"expected 1 member *{BIG_SUFFIX}, found {len(bigs)}")
    big = bigs[0]
    if big["method"] != 8:
        raise FatalObjectError(f"big npy compression method {big['method']} != 8 (deflate)")
    probe_len = 30 + len(big["name"].encode()) + 1024
    lfh = http.with_retry(f"{name} big-npy local header", lambda: http.get_range(
        path, big["header_offset"], big["header_offset"] + probe_len - 1, total, etag))[0]
    rel = parse_local_header(lfh, big["name"])
    if rel > len(lfh):
        raise FatalObjectError("local header extra field longer than probe")
    big = dict(big, data_start=big["header_offset"] + rel)
    return dict(name=name, host=HOST, path=path, url=f"http://{HOST}{path}",
                total_size=total, etag=etag, last_modified=lastmod,
                cd_offset=cd_off, cd_size=cd_size, n_members=n_total,
                members=members, big=big, created=now_iso())


def load_or_build_index(http, name):
    p = f"{RAW}/{name}.index.json"
    if os.path.exists(p):
        with open(p) as f:
            idx = json.load(f)
        log.info(f"INDEX {name}: cached {p}")
        return idx
    idx = build_index(http, name)
    write_json_atomic(p, idx)
    b = idx["big"]
    log.info(f"INDEX {name}: size={idx['total_size']} members={idx['n_members']} "
             f"big csize={b['csize']} usize={b['usize']} data_start={b['data_start']} -> {p}")
    return idx


def meta_dir(name):
    return f"{OUT}/{name}_meta"


def store_meta(name, member, data):
    """CRC32/size check of an inflated small member, then atomic write."""
    crc = zlib.crc32(data) & 0xFFFFFFFF
    if crc != member["crc"] or len(data) != member["usize"]:
        raise RetryableError(f"CRC/size mismatch for {member['name']}: crc {crc:08x} vs "
                             f"{member['crc']:08x}, size {len(data)} vs {member['usize']}")
    dst = f"{meta_dir(name)}/{os.path.basename(member['name'])}"
    write_bytes_atomic(dst, data)
    return dst


def meta_ok(name, member):
    dst = f"{meta_dir(name)}/{os.path.basename(member['name'])}"
    return (fsize(dst) == member["usize"] and crc32_file(dst) == member["crc"])


def small_members(members):
    return [m for m in members
            if not m["name"].endswith("/") and not m["name"].endswith(BIG_SUFFIX)]


def fetch_small_members(http, idx):
    name, path = idx["name"], idx["path"]
    os.makedirs(meta_dir(name), exist_ok=True)
    offsets = sorted(m["header_offset"] for m in idx["members"])
    got = {}
    for m in small_members(idx["members"]):
        base = os.path.basename(m["name"])
        if meta_ok(name, m):
            got[base] = dict(crc32=f"{m['crc']:08x}", size=m["usize"], crc_ok=True, cached=True)
            continue
        nxt = [o for o in offsets if o > m["header_offset"]]
        end = (nxt[0] if nxt else idx["cd_offset"]) - 1

        def fetch_one(m=m, end=end):
            buf = http.get_range(path, m["header_offset"], end,
                                 idx["total_size"], idx["etag"])[0]
            rel = parse_local_header(buf, m["name"])
            comp = buf[rel:rel + m["csize"]]
            if len(comp) != m["csize"]:
                raise FatalObjectError(f"member {m['name']} truncated in its byte range")
            if m["method"] == 8:
                data = zlib.decompress(comp, -15)
            elif m["method"] == 0:
                data = comp
            else:
                raise FatalObjectError(f"unsupported method {m['method']} for {m['name']}")
            return store_meta(name, m, data)

        http.with_retry(f"{name} meta {base}", fetch_one)
        got[base] = dict(crc32=f"{m['crc']:08x}", size=m["usize"], crc_ok=True, cached=False)
    log.info(f"META {name}: {len(got)} small members OK (CRC32 verified) -> {meta_dir(name)}")
    return got


class Hit0Writer:
    """Consumes the inflated npy stream; writes a (600, ncols) float32 npy with
    the first 600 rows byte-for-byte."""

    def __init__(self, fobj, n_rows=N_ROWS):
        self.f = fobj
        self.n_rows = n_rows
        self.head = bytearray()
        self.parsed = False
        self.src_header = None
        self.src_header_len = None
        self.ncols = None
        self.need = None
        self.written = 0
        self.inflated = 0

    @property
    def done(self):
        return self.parsed and self.written >= self.need

    @property
    def need_total(self):
        """inflated bytes required (source header + 600 rows), None until known."""
        return None if not self.parsed else self.src_header_len + self.need

    def _try_parse(self):
        h = self.head
        if len(h) < 12:
            return False
        if bytes(h[:6]) != b"\x93NUMPY":
            raise FatalObjectError("inflated stream does not start with the npy magic")
        major = h[6]
        if major == 1:
            hl, off = struct.unpack_from("<H", h, 8)[0], 10
        elif major in (2, 3):
            hl, off = struct.unpack_from("<I", h, 8)[0], 12
        else:
            raise FatalObjectError(f"unsupported npy version {major}")
        if len(h) < off + hl:
            return False
        d = ast.literal_eval(bytes(h[off:off + hl]).decode("latin1"))
        shape = tuple(d["shape"])
        if d["descr"] != "<f4" or d["fortran_order"] or len(shape) != 2 or shape[0] != N_ROWS_SRC:
            raise FatalObjectError(f"unexpected npy header {d}")
        self.src_header = d
        self.src_header_len = off + hl
        self.ncols = int(shape[1])
        self.need = self.n_rows * self.ncols * 4
        np.lib.format.write_array_header_1_0(
            self.f, {"descr": "<f4", "fortran_order": False, "shape": (self.n_rows, self.ncols)})
        self.parsed = True
        return True

    def feed(self, b):
        self.inflated += len(b)
        if not b or self.done:
            return
        if not self.parsed:
            self.head += b
            if not self._try_parse():
                return
            b = bytes(self.head[self.src_header_len:])
            self.head = None
        take = min(len(b), self.need - self.written)
        if take > 0:
            self.f.write(memoryview(b)[:take])
            self.written += take


def stream_big_npy(http, idx, writer):
    """Download (resuming) the compressed prefix of the big npy until `writer`
    has 600 rows.  Returns the number of compressed bytes kept on disk."""
    name, big = idx["name"], idx["big"]
    part = f"{RAW}/{name}.npy.deflate.part"
    final = f"{RAW}/{name}.npy.deflate"
    zobj = zlib.decompressobj(-15)

    src = final if os.path.exists(final) else (part if os.path.exists(part) else None)
    if src == final and os.path.exists(part):
        log.warning(f"{name}: both .deflate and .part exist; using .deflate, leaving .part untouched")
    L = 0
    if src is not None:
        size0 = fsize(src)
        log.info(f"RESUME {name}: local {os.path.basename(src)} has {size0} bytes "
                 f"({mb(size0):.1f} MB) -> replaying into zlib state; resume offset L={size0}")
        t0 = time.time()
        with open(src, "rb") as f:
            while True:
                b = f.read(REPLAY_CHUNK)
                if not b:
                    break
                L += len(b)
                try:
                    writer.feed(zobj.decompress(b))
                except zlib.error as e:
                    raise FatalObjectError(f"{src} is not a valid deflate prefix at <= {L} bytes: {e}") from e
        rows_ready = writer.written // (writer.ncols * 4) if writer.parsed else 0
        log.info(f"RESUME {name}: replay done in {time.time() - t0:.1f}s, inflated "
                 f"{mb(writer.inflated):.1f} MB, rows_ready={rows_ready}")
    if src == final:
        if not writer.done:
            raise FatalObjectError(f"{final} exists but does not contain 600 rows")
        return L

    if writer.done:
        os.replace(part, final)
        log.info(f"{name}: .part already sufficient ({L} B) -> renamed to {os.path.basename(final)}")
        return L

    csize, ds = big["csize"], big["data_start"]
    k_backoff = 0
    with open(part, "ab") as pf:
        try:
            since_sync = 0
            while not writer.done:
                if L >= csize or zobj.eof:
                    raise FatalObjectError("member exhausted before 600 rows were decoded")
                start = ds + L
                log.info(f"STREAM {name}: GET Range bytes={start}- (member offset L={L}, "
                         f"{'resume' if L > 0 else 'fresh'} start)")
                try:
                    resp = http.open_stream(idx["path"], start, idx["total_size"], idx["etag"])
                except FatalObjectError:
                    http.close()
                    raise
                except NET_ERRORS as e:
                    http.close()
                    wait = min(BACKOFF_MAX, BACKOFF_START * (2 ** k_backoff))
                    k_backoff += 1
                    log.warning(f"RETRY {name} stream open: {type(e).__name__}: {e} ; "
                                f"sleep {wait}s (attempt {k_backoff}); resume offset L={L}")
                    time.sleep(wait)
                    continue
                t_conn = time.time()
                t_last, L_last, L_conn0 = t_conn, L, L
                while not writer.done:
                    try:
                        t_rd = time.time()
                        chunk = resp.read(min(CHUNK, csize - L))
                        http.net_active_s += time.time() - t_rd
                        if not chunk:
                            raise RetryableError("server closed the stream (EOF)")
                    except NET_ERRORS as e:
                        http.close()
                        pf.flush()
                        os.fsync(pf.fileno())
                        since_sync = 0
                        wait = min(BACKOFF_MAX, BACKOFF_START * (2 ** k_backoff))
                        k_backoff += 1
                        log.warning(f"RETRY {name} stream: {type(e).__name__}: {e} ; "
                                    f"sleep {wait}s (attempt {k_backoff}); resume offset L={L}")
                        time.sleep(wait)
                        break
                    pf.write(chunk)
                    L += len(chunk)
                    http.net_bytes += len(chunk)
                    since_sync += len(chunk)
                    try:
                        writer.feed(zobj.decompress(chunk))
                    except zlib.error as e:
                        raise FatalObjectError(f"inflate error at member offset ~{L}: {e}") from e
                    if since_sync >= FSYNC_EVERY:
                        pf.flush()
                        os.fsync(pf.fileno())
                        since_sync = 0
                    if L - L_conn0 >= (8 << 20):
                        k_backoff = 0
                    t = time.time()
                    if t - t_last >= LOG_EVERY_S:
                        need = writer.need_total
                        log.info(f"PROGRESS {name}: part={mb(L):.1f} MB ({100 * L / csize:.1f}% of member) "
                                 f"inflated={mb(writer.inflated):.1f}/{mb(need) if need else float('nan'):.1f} MB "
                                 f"inst={mb(L - L_last) / (t - t_last):.2f} MB/s "
                                 f"conn_avg={mb(L - L_conn0) / (t - t_conn):.2f} MB/s")
                        t_last, L_last = t, L
            http.close()
        finally:
            pf.flush()
            os.fsync(pf.fileno())
    os.replace(part, final)
    log.info(f"STREAM {name}: done; kept {L} compressed bytes ({100 * L / csize:.2f}% of member) "
             f"-> {os.path.basename(final)}")
    return L


def finalize(name, writer, tmp_f, tmp_path, extra):
    tmp_f.flush()
    os.fsync(tmp_f.fileno())
    tmp_f.close()
    dst = f"{OUT}/{name}_hit0.npy"
    digest = sha256_file(tmp_path)
    os.replace(tmp_path, dst)

    arr = np.load(dst, mmap_mode="r")
    md = meta_dir(name)
    vid = np.load(f"{md}/vertexID.npy")
    ang = np.load(f"{md}/angle.npy")
    dist = np.load(f"{md}/distance.npy")
    mic = np.load(f"{md}/micID.npy")
    v0 = vid[:N_ROWS]
    combos = {(float(a), float(d), float(m)) for a, d, m in
              zip(ang[:N_ROWS].ravel(), dist[:N_ROWS].ravel(), mic[:N_ROWS].ravel(), strict=True)}
    n_nonfinite = int((~np.isfinite(arr)).sum())
    checks = dict(
        hit0_shape_ok=(tuple(arr.shape) == (N_ROWS, writer.ncols) and arr.dtype == np.float32),
        vertexID_hit0_all_equal=bool(np.all(v0 == v0[0])),
        combos_unique_600=(len(combos) == N_ROWS),
        meta_rows_3000=(vid.shape[0] == ang.shape[0] == dist.shape[0] == mic.shape[0] == N_ROWS_SRC),
        usize_consistent=(extra.get("member_usize") is None or
                          extra["member_usize"] == writer.src_header_len + N_ROWS_SRC * writer.ncols * 4),
        all_finite=(n_nonfinite == 0),
    )
    done = dict(
        name=name,
        ncols=writer.ncols,
        n_rows=N_ROWS,
        src_shape=list(writer.src_header["shape"]),
        src_header_len=writer.src_header_len,
        vertexID_hit0=int(v0[0]),
        vertexID_row600=int(vid[N_ROWS]),
        n_distinct_angle_distance_mic=len(combos),
        n_nonfinite=n_nonfinite,
        hit0_path=dst,
        hit0_bytes=os.path.getsize(dst),
        hit0_sha256=digest,
        checks=checks,
        checks_ok=all(checks.values()),
        finished_at=now_iso(),
        **extra,
    )
    write_json_atomic(f"{OUT}/{name}.done", done)
    lvl = logging.INFO if done["checks_ok"] else logging.ERROR
    log.log(lvl, f"CHECK {name}: ncols={writer.ncols} vertexID_hit0={done['vertexID_hit0']} "
                 f"distinct(a,d,m)={len(combos)} nonfinite={n_nonfinite} checks_ok={done['checks_ok']} "
                 f"{'' if done['checks_ok'] else checks}")
    return done


def process_remote(http, name):
    t0 = time.time()
    net0 = http.net_bytes
    idx = load_or_build_index(http, name)
    meta = fetch_small_members(http, idx)
    tmp_path = f"{OUT}/{name}_hit0.npy.tmp"
    tmp_f = open(tmp_path, "wb")
    try:
        writer = Hit0Writer(tmp_f)
        L = stream_big_npy(http, idx, writer)
    except BaseException:
        tmp_f.close()
        raise
    big = idx["big"]
    return finalize(name, writer, tmp_f, tmp_path, dict(
        source="remote", url=idx["url"], zip_size=idx["total_size"], etag=idx["etag"],
        member_crc32=f"{big['crc']:08x}", member_csize=big["csize"], member_usize=big["usize"],
        data_start=big["data_start"], compressed_bytes=L,
        compressed_fraction=L / big["csize"], deflate_path=f"{RAW}/{name}.npy.deflate",
        meta_files=meta, net_bytes_this_run=http.net_bytes - net0,
        elapsed_s=round(time.time() - t0, 1)))


def process_local(name):
    t0 = time.time()
    zp = f"{LOCAL_ZIP_DIR}/{name}.zip"
    os.makedirs(meta_dir(name), exist_ok=True)
    meta = {}
    with zipfile.ZipFile(zp) as z:
        infos = z.infolist()
        bigs = [i for i in infos if i.filename.endswith(BIG_SUFFIX)]
        if len(bigs) != 1:
            raise FatalObjectError(f"expected 1 member *{BIG_SUFFIX} in {zp}")
        big = bigs[0]
        for i in infos:
            if i.is_dir() or i is big:
                continue
            m = dict(name=i.filename, crc=i.CRC, usize=i.file_size)
            base = os.path.basename(i.filename)
            if not meta_ok(name, m):
                store_meta(name, m, z.read(i))
            meta[base] = dict(crc32=f"{i.CRC:08x}", size=i.file_size, crc_ok=True)
        log.info(f"META {name}: {len(meta)} small members OK (local zip, CRC32 verified)")
        tmp_path = f"{OUT}/{name}_hit0.npy.tmp"
        tmp_f = open(tmp_path, "wb")
        try:
            writer = Hit0Writer(tmp_f)
            with z.open(big) as f:
                while not writer.done:
                    b = f.read(CHUNK)
                    if not b:
                        raise FatalObjectError("member ended before 600 rows")
                    writer.feed(b)
        except BaseException:
            tmp_f.close()
            raise
    return finalize(name, writer, tmp_f, tmp_path, dict(
        source="local_zip", zip_path=zp, member_crc32=f"{big.CRC:08x}",
        member_csize=big.compress_size, member_usize=big.file_size,
        compressed_bytes=None, meta_files=meta, elapsed_s=round(time.time() - t0, 1)))


def _on_sigterm(signum, frame):
    raise SystemExit(128 + signum)


def main(argv):
    setup_logging()
    os.makedirs(RAW, exist_ok=True)
    all_names = read_names()
    names = argv if argv else all_names
    unknown = [n for n in names if n not in all_names]
    if unknown:
        log.warning(f"names not in {NAMES_FILE}: {unknown}")

    lock_f = open(LOCK_PATH, "a")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.error(f"another instance holds {LOCK_PATH}; exiting (only one connection allowed)")
        return 2
    except OSError as e:
        log.warning(f"flock unsupported on this filesystem ({e}); continuing without a lock")
    signal.signal(signal.SIGTERM, _on_sigterm)

    http = SingleConn()
    t_run = time.time()
    log.info(f"===== START pid={os.getpid()} objects={len(names)} out={OUT} =====")
    failures = []
    try:
        for name in names:
            if os.path.exists(f"{OUT}/{name}.done"):
                log.info(f"SKIP {name}: .done exists")
                continue
            log.info(f">>> {name}")
            try:
                if name in LOCAL_OBJECTS and os.path.exists(f"{LOCAL_ZIP_DIR}/{name}.zip"):
                    process_local(name)
                else:
                    process_remote(http, name)
            except FatalObjectError as e:
                log.error(f"FAILED {name}: {e}")
                failures.append(name)
                continue
            except Exception as e:
                log.exception(f"FAILED {name}: unexpected {type(e).__name__}: {e}")
                failures.append(name)
                continue
            finally:
                http.close()
            dones = [n for n in all_names if os.path.exists(f"{OUT}/{n}.done")]
            kept = 0
            for n in dones:
                with open(f"{OUT}/{n}.done") as f:
                    kept += json.load(f).get("compressed_bytes") or 0
            wall = time.time() - t_run
            log.info(f"done {len(dones)}/{len(all_names)} | downloaded this run {http.net_bytes / 1e9:.3f} GB "
                     f"| compressed prefix of finished objects {kept / 1e9:.3f} GB | mean speed "
                     f"{mb(http.net_bytes) / max(wall, 1e-9):.2f} MB/s (wall clock) / "
                     f"{mb(http.net_bytes) / max(http.net_active_s, 1e-9):.2f} MB/s (while transferring)")
    except SystemExit as e:
        log.warning(f"===== TERMINATED (signal/exit {e.code}); rerun the same command to resume =====")
        raise
    finally:
        http.close()
    left = [n for n in names if not os.path.exists(f"{OUT}/{n}.done")]
    log.info(f"===== END: requested={len(names)} not_done={len(left)} failures={failures} "
             f"wall={time.time() - t_run:.0f}s net={http.net_bytes / 1e9:.3f} GB =====")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
