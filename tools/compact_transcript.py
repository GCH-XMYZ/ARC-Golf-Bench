"""Copy a legacy transcript to lossless v2 storage and verify every message.

Original artifacts are never edited. The JSON array is parsed incrementally,
so conversion does not require loading the historical multi-GB file into RAM.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from cgbench.artifacts import atomic_json
from cgbench.message_store import MessageStore, load_messages


def iter_legacy(path):
    decoder = json.JSONDecoder()
    buffer = ''
    started = False
    expect_value = True
    ended = False
    with open(path, encoding='utf-8') as stream:
        eof = False
        while True:
            buffer = buffer.lstrip()
            if not started and buffer:
                if buffer[0] != '[':
                    raise ValueError('Expected a legacy JSON array')
                started = True
                buffer = buffer[1:].lstrip()
            if ended:
                if buffer.strip() or stream.read().strip():
                    raise ValueError('Trailing transcript data')
                return
            if started and buffer:
                if buffer[0] == ']':
                    buffer = buffer[1:]
                    ended = True
                    continue
                if not expect_value:
                    if buffer[0] != ',':
                        raise ValueError('Missing message separator')
                    buffer = buffer[1:].lstrip()
                    expect_value = True
                try:
                    value, stop = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    if eof:
                        raise
                else:
                    if not isinstance(value, dict):
                        raise ValueError('Expected normalized message object')
                    yield value
                    buffer = buffer[stop:]
                    expect_value = False
                    continue
            if eof:
                raise ValueError('Incomplete transcript array')
            chunk = stream.read(1024*1024)
            eof = not chunk
            buffer += chunk


def fingerprint(digest, message):
    data = json.dumps(message, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')
    digest.update(hashlib.sha256(data).digest())


def peak_memory_bytes():
    if os.name != 'nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize',
                'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                                       ctypes.POINTER(Counters), wintypes.DWORD]
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize


def run(args):
    start = time.monotonic()
    if args.output.exists() and not args.verify_existing:
        raise ValueError('Use a new output directory; existing artifacts are preserved')
    store = None if args.verify_existing else MessageStore(args.output)
    if args.verify_existing:
        existing = load_messages(args.output)
        if not hasattr(existing, 'path'):
            raise ValueError('Verification requires an existing compact store')
    original_digest = hashlib.sha256()
    count = 0
    for message in iter_legacy(args.input/'messages.json'):
        fingerprint(original_digest, message)
        if store is not None:
            store.append(message)
        count += 1
        if store is not None and count % 256 == 0:
            store.checkpoint()
    if store is not None:
        store.checkpoint()
    replay_digest = hashlib.sha256()
    for message in load_messages(args.output):
        fingerprint(replay_digest, message)
    if original_digest.digest() != replay_digest.digest():
        raise ValueError('Replay mismatch: conversion is not lossless')
    if (args.input/'trace.json').exists():
        shutil.copyfile(args.input/'trace.json', args.output/'trace.json')
    old_bytes = (args.input/'messages.json').stat().st_size
    store_path = store.path if store is not None else existing.path
    new_bytes = store_path.stat().st_size + (args.output/'messages.json').stat().st_size
    report = {'source':str(args.input.resolve()), 'messages':count,
              'old_bytes':old_bytes, 'new_bytes':new_bytes,
              'reduction_percent':round((1-new_bytes/old_bytes)*100, 3),
              'all_messages_replay_identical':True,
              'ordered_messages_sha256':original_digest.hexdigest(),
              'peak_process_working_set_bytes':peak_memory_bytes(),
              'elapsed_s':round(time.monotonic()-start, 3)}
    report['mode'] = 'verify_existing' if args.verify_existing else 'convert_and_verify'
    atomic_json(args.output/'conversion.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-existing', action='store_true',
                        help='Verify an already committed conversion without rewriting its database')
    run(parser.parse_args())
