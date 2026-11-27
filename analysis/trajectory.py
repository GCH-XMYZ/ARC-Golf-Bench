"""Stream a complete trajectory as readable JSONL, storing each message once."""
import argparse
import hashlib
import json
from pathlib import Path

from cgbench.artifacts import file_record
from cgbench.message_store import load_messages


def export_trial(folder, output):
    folder, output = Path(folder), Path(output)
    messages = load_messages(folder)
    trace = json.loads((folder/'trace.json').read_text(encoding='utf-8'))
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = [folder/'trace.json', folder/'messages.json']
    if hasattr(messages, 'path'):
        paths.append(messages.path)
    seen = set()
    with output.open('w', encoding='utf-8', newline='\n') as stream:
        def emit(value):
            stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'))+'\n')

        def reference(index):
            message = dict(messages[index])
            identity = {'id':message.pop('id')} if 'id' in message else {}
            raw = json.dumps(message, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':')).encode('utf-8')
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in seen:
                emit({'type':'message','ref':digest,'message':message})
                seen.add(digest)
            return {'ref':digest, **identity}

        emit({'type':'header','format':'cgbench.trajectory.v1',
              'source_sha256':{p.name:file_record(p)['sha256'] for p in paths},
              'trace':{k:v for k,v in trace.items() if k not in ('events','request_attempts')}})
        for event in trace.get('events', []):
            row = {'type':event['action'], 'event':event}
            if event.get('request_message_range') is not None:
                row['context'] = [reference(i) for i in range(*event['request_message_range'])]
            if event.get('response_message_index') is not None:
                row['message'] = reference(event['response_message_index'])
            emit(row)
        for attempt in trace.get('request_attempts', []):
            row = {'type':'attempt','attempt':attempt}
            if attempt.get('request_message_range') is not None:
                row['context'] = [reference(i) for i in range(*attempt['request_message_range'])]
            emit(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export_trial(args.input, args.output)


if __name__ == '__main__':
    main()
