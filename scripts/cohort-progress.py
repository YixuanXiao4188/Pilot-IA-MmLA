"""Read-only progress from actual source timestamps in ongoing local jobs."""
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parent.parent
base = ROOT / '.local-data/results/new-cohort-2026-12-07'
result = {}
for source in ('P06', 'P03', 'P04', 'P05', 'P02', 'P01'):
    folder = base / source
    receipts = list(folder.glob('clips/*/extraction.json'))
    active = []
    for path in folder.glob('clips/*/extraction.started.json'):
        if (path.parent / 'extraction.json').exists():
            continue
        receipt = json.loads(path.read_text())
        media_path = path.parent / 'media.json'
        media = json.loads(media_path.read_text()) if media_path.exists() else {}
        record = {'response_id': receipt.get('response_context', {}).get('response_id'),
                  'duration_seconds': media.get('container_duration_seconds')}
        for name in ('visual', 'openface', 'audio', 'research'):
            if (path.parent / (name + '_result.json')).exists():
                record[name] = json.loads((path.parent / (name + '_result.json')).read_text()).get('status')
        partial = path.parent / 'visual/visual_samples.partial.jsonl.gz'
        if partial.exists():
            count, last = 0, None
            try:
                with gzip.open(partial, 'rt') as stream:
                    for line in stream:
                        row = json.loads(line)
                        count += 1
                        last = row.get('end')
            except (EOFError, OSError, json.JSONDecodeError):
                pass  # A writer may not yet have flushed the current gzip member.
            record['visual_frames_written'] = count
            record['visual_source_seconds_written'] = last
        active.append(record)
    result[source] = {'completed_recordings': len(receipts), 'active': active,
                       'batch_status': json.loads((folder / 'batch.json').read_text())['status'] if (folder / 'batch.json').exists() else 'running' if folder.exists() else 'queued'}
finish = ROOT / '.local-data/extraction-audit/new-cohort-2026-12-07/finish-progress.json'
if finish.exists():
    result['finish_pipeline'] = json.loads(finish.read_text())
print(json.dumps(result, indent=2))
