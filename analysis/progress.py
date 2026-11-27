"""Reconstruct solution-size curves from retained, hash-checked source artifacts."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tokenize


def source_length(data):
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    # Decode bytes directly: CRLF is two characters; no newline conversion.
    return len(data.decode(encoding)), encoding


def analyze_progress(folder):
    folder = Path(folder).resolve()
    curve = json.loads((folder / 'progress_curve.json').read_text(encoding='utf-8'))
    points = []
    best = None
    for point in curve.get('points', []):
        row = dict(point)
        row.update(solution_chars=point.get('solution_chars'), source_encoding=point.get('source_encoding'))
        relative = point.get('best_artifact')
        if relative:
            try:
                path = (folder / relative).resolve()
                path.relative_to(folder)
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != point.get('best_sha256') or len(data) != point.get('best_bytes'):
                    raise ValueError('artifact hash/size mismatch')
                row['artifact_integrity'] = 'verified'
                try:
                    row['solution_chars'], row['source_encoding'] = source_length(data)
                except (UnicodeError, SyntaxError, LookupError) as exc:
                    row['character_count_error'] = str(exc)
                if best is None or point['best_bytes'] < best['bytes']:
                    best = {'bytes': point['best_bytes'], 'chars': row['solution_chars'],
                            'artifact': relative, 'output_tokens': point['output_tokens']}
            except (OSError, ValueError) as exc:
                row.update(artifact_integrity='error', artifact_integrity_error=str(exc))
        else:
            row['artifact_integrity'] = ('omitted_by_policy' if point.get('artifact_status') == 'omitted_by_policy' else 'unavailable')
            if point.get('character_count_source') == 'runtime_hash_checked_source' and point.get('best_bytes') is not None:
                if best is None or point['best_bytes'] < best['bytes']:
                    best = {'bytes':point['best_bytes'], 'chars':row['solution_chars'],
                            'artifact':None, 'output_tokens':point['output_tokens']}
        row['best_so_far_bytes'] = best['bytes'] if best else None
        row['best_so_far_solution_chars'] = best['chars'] if best else None
        row['best_so_far_artifact'] = best['artifact'] if best else None
        points.append(row)
    return {'source': str(folder), 'interval': curve.get('interval'),
            'output_token_axis_complete': curve.get('output_token_axis_complete'),
            'character_definition': 'Unicode code points decoded with Python source encoding; CRLF=2; BOM excluded',
            'selection_metric': 'minimum verified file bytes; character series follows the same selected solution',
            'points': points}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze_progress(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Reconstructed {len(result["points"])} saved observations -> {args.output}')


if __name__ == '__main__': main()
