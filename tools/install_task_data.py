"""Install the exact benchmark data from a local download or full release."""
import argparse
import hashlib
import json
from pathlib import Path


START_TEST = Path(__file__).resolve().parents[1] / 'Start_test'


def install(source, *, original_numbering):
    manifest = json.loads((START_TEST / 'task_data_sha256.json').read_text(encoding='utf-8'))
    verified = {}
    problems = []
    for relative, record in manifest.items():
        target = START_TEST / relative
        name = f"task{record['source_task_id']:03d}.json" if original_numbering else relative
        try:
            data = (source / name).read_bytes()
        except OSError as exc:
            problems.append(f'{name}: {exc.strerror}')
            continue
        if hashlib.sha256(data).hexdigest() != record['sha256']:
            problems.append(f'{name}: SHA-256 mismatch')
        elif target.exists() and target.read_bytes() != data:
            problems.append(f'{relative}: existing output differs')
        else:
            verified[target] = data
    if problems:
        raise SystemExit('Data validation failed:\n' + '\n'.join(problems))
    for target, data in verified.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.open('xb') as stream:
                stream.write(data)
    print(f'Verified {len(verified)} task files in {START_TEST}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--original-numbering', action='store_true')
    args = parser.parse_args()
    install(args.source, original_numbering=args.original_numbering)


if __name__ == '__main__':
    main()
