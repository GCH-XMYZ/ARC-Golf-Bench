"""Lossless transcript replay, crash boundaries, integrity and memory scaling."""
import copy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from unittest import mock

from cgbench.message_store import MessageStore, load_messages
from cgbench.recorder import TrialRecorder, make_message
from analysis.cot import extract_trial


class MessageStoreTests(unittest.TestCase):
    def test_roundtrip_history_reasoning_signatures_and_reserved_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MessageStore(tmp)
            text = '完整思考🧪\n' * 500
            message = {'id':'a1b2c3d4', 'role':'assistant',
                'content':[{'type':'reasoning','reasoning':text,'signature':'opaque+/='}],
                'metadata':{'reasoning_channels':{'text':text},
                            '$cgbench_text':'literal', '$cgbench_object':[1,2]}}
            expected = []
            for i in range(25):
                item = copy.deepcopy(message)
                item['id'] = str(i)
                expected.append(item)
                store.append(item)
            store.extend([{'role':'user','content':''}, {'id':None,'content':'null id'}])
            expected.extend([{'role':'user','content':''}, {'id':None,'content':'null id'}])
            store.checkpoint()
            self.assertEqual(list(load_messages(tmp)), expected)
            with closing(sqlite3.connect(store.path)) as conn:
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM objects').fetchone()[0], 4)
            self.assertLess(store.path.stat().st_size, len(json.dumps(expected).encode())//5)

    def test_response_indices_and_cot_export_match_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            legacy = TrialRecorder(framework='claude-code', trial_id='t')
            compact = TrialRecorder(framework='claude-code', trial_id='t', artifact_dir=folder/'v2')
            for rec in (legacy,compact):
                for turn in range(3):
                    rec.begin_turn()
                    rec.record_request({'system':'system','messages':[
                        {'role':'user','content':'task'},
                        *[{'role':'assistant','content':'previous answer'}]*turn]}, protocol='anthropic')
                    response = make_message('assistant', [{'type':'reasoning','reasoning':'完整思考'*150},
                        {'type':'tool_use','name':'Bash','id':'call-1','input':{'command':'true'}}])
                    rec.record_response(response, stop_reason='max_tokens')
            from cgbench.artifacts import atomic_json
            (folder/'legacy').mkdir()
            atomic_json(folder/'legacy/messages.json', legacy.messages())
            atomic_json(folder/'legacy/trace.json', legacy.trace())
            a,b = extract_trial(folder/'legacy'), extract_trial(folder/'v2')
            self.assertTrue(b['index_complete'])
            self.assertEqual(a['responses'], b['responses'])
            self.assertEqual(len(compact.messages()), len(legacy.messages()))
            self.assertIsInstance(compact.artifact_messages(), dict)

    def test_committed_data_survives_unfinished_next_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MessageStore(tmp)
            store.append({'id':'first','content':'durable'*1000})
            store.checkpoint()
            store.append({'id':'unfinished','content':'pending'*1000})
            # Simulate an interrupted transaction, leaving the committed manifest.
            store._conn.rollback()
            store._conn.close()
            store._conn = None
            self.assertEqual(list(load_messages(tmp)), [{'id':'first','content':'durable'*1000}])

    def test_abrupt_writer_exit_preserves_committed_prefix_for_readonly_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = '''
import os, secrets, sys
from cgbench.message_store import MessageStore
store = MessageStore(sys.argv[1])
store.append({'id':'committed','content':'complete thinking'})
store.checkpoint()
store._connection().execute('PRAGMA cache_size=5')
store.append({'id':'unfinished','content':secrets.token_hex(65536)})
os._exit(23)
'''
            result = subprocess.run([sys.executable,'-c',code,tmp], capture_output=True)
            self.assertEqual(result.returncode, 23, result.stderr.decode(errors='replace'))
            self.assertEqual(list(load_messages(tmp)),
                             [{'id':'committed','content':'complete thinking'}])

    def test_trajectory_export_reconstructs_context_with_tool_results(self):
        from analysis.trajectory import export_trial
        with tempfile.TemporaryDirectory() as tmp:
            rec = TrialRecorder(framework='claude-code', trial_id='t', artifact_dir=tmp)
            rec.begin_turn()
            rec.record_request({'messages':[{'role':'user','content':'task'},
                {'role':'user','content':[{'type':'tool_result','tool_use_id':'call',
                                          'content':'完整工具输出'*200}]}]}, protocol='anthropic')
            rec.record_response(make_message('assistant', 'answer'), stop_reason='end_turn')
            path = Path(tmp)/'trajectory.jsonl'
            export_trial(tmp, path)
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            objects = {r['ref']:r['message'] for r in rows if r['type']=='message'}
            request = next(r for r in rows if r['type']=='request')
            restored = [{**objects[r['ref']], **({'id':r['id']} if 'id' in r else {})}
                        for r in request['context']]
            self.assertEqual(restored, load_messages(tmp)[:2])

    def test_missing_or_corrupt_store_is_not_silently_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MessageStore(tmp)
            store.append({'content':'important'*1000})
            store.checkpoint()
            with closing(sqlite3.connect(store.path)) as conn:
                conn.execute("UPDATE objects SET payload=x'00'")
                conn.commit()
            with self.assertRaises(Exception):
                load_messages(tmp)[0]
            store.path.unlink()
            with self.assertRaises(sqlite3.OperationalError):
                load_messages(tmp)[0]

    def test_recorded_history_does_not_accumulate_text_in_python_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MessageStore(tmp)
            tracemalloc.start()
            for turn in range(20):
                # Different texts cannot be hidden by object interning; repeat
                # full history with fresh normalized message IDs as the CLI does.
                for previous in range(turn+1):
                    store.append({'id':str(turn)+'-'+str(previous),
                                  'content':str(previous)+('reasoning words '*6000)})
                store.checkpoint()
            retained, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.assertLess(retained, 1_000_000)
            self.assertLess(peak, 3_000_000)
            self.assertEqual(len(load_messages(tmp)), 210)

    def test_disk_failure_keeps_previous_commit_and_marks_evidence_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = TrialRecorder(framework='claude-code', trial_id='t', artifact_dir=tmp)
            rec.begin_turn()
            rec.record_request({'messages':[{'role':'user','content':'durable'}]}, protocol='anthropic')
            with mock.patch.object(rec._messages, '_put', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    rec.record_response(make_message('assistant', 'not saved'))
            self.assertGreater(rec.trace()['recording_failures'], 0)
            self.assertEqual([m['content'] for m in load_messages(tmp)], ['durable'])

    def test_missing_database_marks_artifact_manifest_incomplete(self):
        from cgbench.runner import post_process_task
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = TrialRecorder(framework='claude-code', trial_id='t', artifact_dir=root/'task001')
            rec.record_response(make_message('assistant','text'))
            manifest = rec.artifact_messages()
            rec._messages.path.unlink()
            result = {'_trace':rec.trace(), '_messages':manifest, 'progress_curve':{'points':[]}}
            post_process_task(result, 'task001', root)
            self.assertFalse(result['artifact_save']['complete'])
            self.assertEqual(result['artifact_save']['files'][manifest['store']]['status'], 'error')


if __name__ == '__main__':
    unittest.main()
