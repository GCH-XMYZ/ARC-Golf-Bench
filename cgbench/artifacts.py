"""Lossless artifact transfers and atomic host writes; no derived analysis."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile


def atomic_bytes(path, data, *, mode=None):
    """Write *data* atomically.

    ``mode`` is optional and only applied on POSIX; host artifacts keep
    their historical 0600 default (mkstemp), while the external judge's
    worker-facing files opt into 0644/0666 because that worker runs as
    uid 65534 in a separate container.  Applying the mode after
    ``os.replace`` keeps the temporary file private until the atomic
    rename, and lets Windows (where mode bits are not meaningful for
    Docker bind mounts) behave exactly as before.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if mode is not None and os.name == 'posix':
            os.chmod(path, mode)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    # iterencode avoids allocating a second full transcript-sized string/bytes.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            for chunk in json.JSONEncoder(ensure_ascii=False, indent=2).iterencode(value):
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


async def container_bytes(env, path, *, timeout=30):
    result = await env.exec(['python', '-c',
        "import base64,sys;sys.stdout.write(base64.b64encode(open(sys.argv[1],'rb').read()).decode())",
        str(path)], timeout=timeout)
    if result.returncode:
        raise OSError(f'lossless artifact read failed (rc={result.returncode})')
    return base64.b64decode(result.stdout or '', validate=True)


def file_record(path):
    """Record what actually reached disk, including empty files."""
    digest = hashlib.sha256()
    size = 0
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
            size += len(chunk)
    return {'bytes': size, 'sha256': digest.hexdigest()}
