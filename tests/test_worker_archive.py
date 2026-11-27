import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from cgbench.external_judge import run_worker
from cgbench.runner import post_process_task
from cgbench.worker_archive import WORKER_ARCHIVE, read_worker_stdout, save_worker_stdout


class TestWorkerArchive(unittest.TestCase):
    def test_many_verifications_leave_one_file_and_preserve_stdout_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            outputs = [f'[0,[[{n}]]]\n'.encode() for n in range(25)] + [b'']
            records = [save_worker_stdout(folder, raw) for raw in outputs]
            self.assertEqual([p.name for p in folder.iterdir()], [WORKER_ARCHIVE])
            self.assertEqual([read_worker_stdout(folder, r) for r in records], outputs)
            with self.assertRaises(ValueError):
                read_worker_stdout(folder, {**records[0], 'stdout_bytes': 1})

    def test_legacy_stdout_still_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = b'[0,[[1]]]\n'
            (folder / 'legacy.jsonl').write_bytes(raw)
            self.assertEqual(read_worker_stdout(folder, {
                'stdout_artifact': 'legacy.jsonl', 'stdout_bytes': len(raw),
                'stdout_sha256': hashlib.sha256(raw).hexdigest(),
            }), raw)

    def test_task_manifest_tracks_archive_and_detects_missing_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / 'task001'
            task.mkdir()
            for name in ('workdir.tar.gz', 'agent_stdout.txt', 'agent_stderr.txt'):
                (task / name).write_bytes(b'')
            (task / 'hook_result.json').write_text('{}', encoding='utf8')
            record = save_worker_stdout(task, b'[0,[[1]]]\n')
            (task / 'external_verification.json').write_text(json.dumps({'results': [record]}), encoding='utf8')
            result = {'_trace': {'events': []}, '_messages': [], 'progress_curve': {'points': []}}
            post_process_task(dict(result), 'task001', root)
            manifest = json.loads((task / 'artifact_manifest.json').read_text(encoding='utf8'))
            self.assertTrue(manifest['complete'])
            self.assertEqual(manifest['files'][WORKER_ARCHIVE]['status'], 'saved')
            (task / WORKER_ARCHIVE).unlink()
            post_process_task(dict(result), 'task001', root)
            manifest = json.loads((task / 'artifact_manifest.json').read_text(encoding='utf8'))
            self.assertFalse(manifest['complete'])
            self.assertEqual(manifest['files'][WORKER_ARCHIVE]['status'], 'error')

    def test_detached_worker_exchange_is_removed_on_startup_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'task001'
            scratch = []

            def docker(command, **kwargs):
                if command[1] != 'run':
                    return 0, b'', b''
                for mount in command:
                    if mount.startswith('type=bind,source=') and 'target=/inputs.jsonl' in mount:
                        path = Path(mount.split('source=')[1].split(',target=')[0])
                        self.assertEqual(path.read_bytes(), b'[[1]]\n')
                        self.assertEqual(path.parent.parent, root)
                        scratch.append(path.parent)
                return 125, b'', b'fixture error'

            with mock.patch('cgbench.external_judge.bounded_command', side_effect=docker):
                with self.assertRaisesRegex(RuntimeError, 'launch failed'):
                    run_worker('worker', 'fixture', root / 'candidate.py', b'[[1]]\n',
                               folder, threading.Event())
            self.assertTrue(scratch)
            self.assertFalse(scratch[0].exists())
            self.assertFalse(list(folder.iterdir()))
