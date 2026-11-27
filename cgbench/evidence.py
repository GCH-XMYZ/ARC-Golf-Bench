"""Small durable diagnostic records, with per-run/trial secret redaction."""
import hashlib
import json
from pathlib import Path
import threading
import time
import traceback
from urllib.parse import urlsplit, urlunsplit
from .logging_utils import log


def public_url(url):
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.rsplit('@', 1)[-1], parts.path, '', ''))


def clean(value, secrets=()):
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, '[REDACTED]')
        return value
    if isinstance(value, dict):
        return {k: ('[REDACTED]' if str(k).lower() in
                    {'authorization', 'x-api-key', 'api_key', 'api-key', 'access_token'}
                    else clean(v, secrets)) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v, secrets) for v in value]
    return value


def exception_record(exc):
    return {'exception_type': f'{type(exc).__module__}.{type(exc).__name__}',
            'message': str(exc), 'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))}


def body_excerpt(body, limit=65536):
    raw = body[:limit]
    return {'body_excerpt': raw.decode('utf-8', 'replace'), 'received_body_bytes': len(body),
            'body_truncated': len(body) > limit, 'excerpt_sha256': hashlib.sha256(raw).hexdigest()}


class EventSink:
    def __init__(self, path, *, identity=None, secrets=()):
        self.path = Path(path) if path is not None else None
        self.identity = identity or {}
        self.secrets = tuple(s for s in secrets if s)
        self._lock = threading.Lock()
        self.failures = 0

    def emit(self, event, **fields):
        record = clean({'ts': time.time(), **self.identity, 'event': event, **fields}, self.secrets)
        if self.path is not None:
            try:
                with self._lock:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                        stream.flush()
                        import os
                        os.fsync(stream.fileno())
            except Exception as exc:
                self.failures += 1
                if self.failures <= 3:
                    log('warn', f'diagnostic record save failed ({self.path.name}): {type(exc).__name__}')
        return record
