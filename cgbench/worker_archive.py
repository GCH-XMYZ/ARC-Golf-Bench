"""Lossless, compressed storage for independent judge stdout."""
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import zlib


WORKER_ARCHIVE = 'worker_outputs.sqlite'
MAX_WORKER_OUTPUT_BYTES = 8 * 1024 * 1024


def save_worker_stdout(folder, raw):
    if len(raw) > MAX_WORKER_OUTPUT_BYTES:
        raise ValueError('worker output limit exceeded')
    digest = hashlib.sha256(raw).hexdigest()
    archive = Path(folder) / WORKER_ARCHIVE
    archive.touch(mode=0o600, exist_ok=True)
    # The default rollback journal protects completed records. Closing after
    # each write leaves no persistent SQLite sidecars.
    with closing(sqlite3.connect(archive)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS stdout '
                   '(sha256 TEXT PRIMARY KEY, bytes INTEGER NOT NULL, payload BLOB NOT NULL)')
        db.execute('INSERT OR IGNORE INTO stdout VALUES (?, ?, ?)',
                   (digest, len(raw), zlib.compress(raw, level=3)))
    return {'stdout_archive': WORKER_ARCHIVE, 'stdout_sha256': digest, 'stdout_bytes': len(raw)}


def read_worker_stdout(folder, record):
    """Read and hash-check an archived record or a legacy per-worker file."""
    folder = Path(folder).resolve()
    digest, size = record['stdout_sha256'], record['stdout_bytes']
    if type(size) is not int or not 0 <= size <= MAX_WORKER_OUTPUT_BYTES:
        raise ValueError('invalid worker output size')
    if 'stdout_archive' in record:
        if record['stdout_archive'] != WORKER_ARCHIVE:
            raise ValueError('invalid worker archive path')
        archive = (folder / WORKER_ARCHIVE).resolve()
        archive.relative_to(folder)
        with closing(sqlite3.connect(archive.as_uri() + '?mode=ro', uri=True)) as db:
            row = db.execute('SELECT bytes, payload FROM stdout WHERE sha256 = ?', (digest,)).fetchone()
        if row is None or row[0] != size:
            raise ValueError('worker output record missing or has wrong size')
        stream = zlib.decompressobj()
        raw = stream.decompress(row[1], size + 1)
        if not stream.eof or stream.unused_data:
            raise ValueError('invalid compressed worker output')
    else:
        path = (folder / record['stdout_artifact']).resolve()
        path.relative_to(folder)
        with path.open('rb') as stream:
            raw = stream.read(size + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('worker output does not match its recorded hash/size')
    return raw
