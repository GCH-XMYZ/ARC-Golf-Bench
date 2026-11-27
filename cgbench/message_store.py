"""Lossless, disk-backed transcripts with deduplicated content and lazy replay.

Trace indices refer to occurrences, including the exact history of each request.
Only unique normalized messages and long strings occupy content storage. No model
content is summarized or removed. SQLite transactions commit at turn boundaries.
"""
from collections.abc import Sequence
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid
import zlib

from .artifacts import atomic_json

FORMAT = 'cgbench.messages.v2'
TEXT_REF = '$cgbench_text'
ESCAPED = '$cgbench_object'


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


class MessageStore(Sequence):
    """Writer retaining only SQLite's bounded page cache between appends."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / ('messages-' + uuid.uuid4().hex[:12] + '.sqlite')
        self._conn = None
        self._count = self._committed = 0
        self.failures = 0
        conn = self._connection()
        # A killed writer leaves only uncommitted WAL frames. Read-only replay
        # can still see the previous commit; DELETE journals would require a
        # writable rollback before analysis. Closing the last connection at
        # each checkpoint folds committed WAL data into the single database.
        conn.execute('PRAGMA journal_mode=WAL')
        conn.executescript('''
            CREATE TABLE objects (digest TEXT PRIMARY KEY, payload BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE occurrences (position INTEGER PRIMARY KEY, digest TEXT NOT NULL, local_id TEXT);
        ''')
        self.checkpoint()

    def _connection(self):
        if self._conn is None:
            self._conn = sqlite3.connect(self.path)
            self._conn.execute('PRAGMA cache_size=-2048')
            self._conn.execute('PRAGMA synchronous=FULL')
        return self._conn

    def _put(self, value):
        raw = _json(value)
        digest = hashlib.sha256(raw).hexdigest()
        conn = self._connection()
        if conn.execute('SELECT 1 FROM objects WHERE digest=?', (digest,)).fetchone() is None:
            conn.execute('INSERT INTO objects VALUES (?,?)', (digest, zlib.compress(raw, 3)))
        return digest

    def _encode(self, value):
        if isinstance(value, str) and len(value) >= 128:
            return {TEXT_REF:self._put(value)}
        if isinstance(value, list):
            return [self._encode(v) for v in value]
        if isinstance(value, dict):
            if TEXT_REF in value or ESCAPED in value:
                return {ESCAPED:[[k, self._encode(v)] for k, v in value.items()]}
            return {k:self._encode(v) for k, v in value.items()}
        return value

    def append(self, message):
        try:
            self._append(message)
        except BaseException:
            self.failures += 1
            if self._conn is not None:
                try:
                    self._conn.rollback()
                finally:
                    self._conn.close()
                    self._conn = None
            self._count = self._committed
            raise

    def _append(self, message):
        # The recorder's random 8-hex ID carries no provider identity; retain it
        # on the occurrence so identical history gets the same content digest.
        value = dict(message)
        local_id = json.dumps(value.pop('id'), ensure_ascii=False) if 'id' in value else None
        digest = self._put(self._encode(value))
        self._connection().execute('INSERT INTO occurrences VALUES (?,?,?)',
                                   (self._count, digest, local_id))
        self._count += 1

    def extend(self, messages):
        for message in messages:
            self.append(message)

    def checkpoint(self):
        if self._conn is not None:
            try:
                self._conn.commit()
                self._committed = self._count
            except BaseException:
                self.failures += 1
                self._conn.rollback()
                self._count = self._committed
                raise
            finally:
                self._conn.close()
                self._conn = None
        manifest = self.manifest()
        try:
            atomic_json(self.folder / 'messages.json', manifest)
        except BaseException:
            self.failures += 1
            raise
        return manifest

    def manifest(self):
        return {'format':FORMAT, 'store':self.path.name, 'count':self._committed,
                'encoding':'utf-8/json+zlib',
                'semantics':'Exact normalized messages, including repeated request contexts; content stored once.'}

    def __len__(self):
        return self._count

    def __getitem__(self, key):
        self.checkpoint()
        return MessageReader(self.folder, self.manifest())[key]


class MessageReader(Sequence):
    """Lazy, read-only replay. Hashes are checked before decoding each object."""

    def __init__(self, folder, manifest):
        self.folder = Path(folder)
        self.manifest = manifest
        name = manifest['store']
        if Path(name).name != name or not name.endswith('.sqlite'):
            raise ValueError('Invalid transcript store path')
        self.path = self.folder / name

    def __len__(self):
        return self.manifest['count']

    @staticmethod
    def _object(conn, digest):
        row = conn.execute('SELECT payload FROM objects WHERE digest=?', (digest,)).fetchone()
        if row is None:
            raise ValueError('Missing transcript object: ' + digest)
        raw = zlib.decompress(row[0])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Corrupt transcript object: ' + digest)
        return json.loads(raw)

    def _decode(self, conn, value):
        if isinstance(value, list):
            return [self._decode(conn, v) for v in value]
        if isinstance(value, dict):
            if TEXT_REF in value:
                return self._object(conn, value[TEXT_REF])
            if ESCAPED in value:
                return {k:self._decode(conn, v) for k,v in value[ESCAPED]}
            return {k:self._decode(conn, v) for k,v in value.items()}
        return value

    def __getitem__(self, key):
        if isinstance(key, slice):
            with closing(self._connect()) as conn:
                return [self._read(conn, i) for i in range(*key.indices(len(self)))]
        if key < 0:
            key += len(self)
        if not 0 <= key < len(self):
            raise IndexError(key)
        # mode=ro prevents accidentally creating an empty database if moved or
        # incompletely copied. Connections never outlive one replayed message.
        with closing(self._connect()) as conn:
            return self._read(conn, key)

    def _connect(self):
        conn = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)
        conn.execute('PRAGMA cache_size=-2048')
        return conn

    def _read(self, conn, key):
        row = conn.execute('SELECT digest,local_id FROM occurrences WHERE position=?', (key,)).fetchone()
        if row is None:
            raise ValueError('Missing transcript occurrence: ' + str(key))
        message = self._decode(conn, self._object(conn, row[0]))
        if row[1] is not None:
            message['id'] = json.loads(row[1])
        return message

    def __iter__(self):
        with closing(self._connect()) as conn:
            for index in range(len(self)):
                yield self._read(conn, index)


def load_messages(folder):
    """Read legacy JSON arrays or replay a v2 transcript without expanding it."""
    folder = Path(folder)
    value = json.loads((folder / 'messages.json').read_text(encoding='utf-8'))
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and value.get('format') == FORMAT:
        return MessageReader(folder, value)
    raise ValueError('Unknown messages.json format')
