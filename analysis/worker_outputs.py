"""Export one independent verification's original stdout, including legacy results."""
import argparse
import json
from pathlib import Path
import sqlite3
import zlib

from cgbench.worker_archive import read_worker_stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task_dir', type=Path)
    parser.add_argument('--index', type=int, required=True,
                        help='zero-based row in external_verification.json results')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((args.task_dir / 'external_verification.json').read_text(encoding='utf-8'))['results']
    if not 0 <= args.index < len(rows):
        parser.error(f'verification index must be between 0 and {len(rows)-1}')
    try:
        raw = read_worker_stdout(args.task_dir, rows[args.index])
    except (OSError, KeyError, ValueError, sqlite3.Error, zlib.error) as exc:
        parser.error(f'could not read worker stdout: {exc}')
    with args.output.open('xb') as out:
        out.write(raw)


if __name__ == '__main__':
    main()
