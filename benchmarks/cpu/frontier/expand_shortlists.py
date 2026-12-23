from pathlib import Path
import argparse
import json

parser = argparse.ArgumentParser(description='Expand frozen multipose SDF shortlists for exact per-pose verification.')
parser.add_argument('source', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
count = 0
for receipt in sorted(args.source.glob('*/*/result.json')):
    destination = args.output / receipt.parent.parent.name / receipt.parent.name
    destination.mkdir(parents=True, exist_ok=True)
    detail = json.loads(receipt.read_text())
    if detail.get('status') == 0:
        for path in sorted((receipt.parent / 'shortlist').glob('*.sdf')):
            records = path.read_bytes().split(b'$$$$\n')
            if records[-1].strip():
                raise ValueError(f'Truncated SDF {path}')
            for index, record in enumerate(records[:-1], 1):
                (destination / f'{path.stem}-r{index:02d}.sdf').write_bytes(record + b'$$$$\n')
                count += 1
    (destination / 'result.json').write_text(json.dumps(detail))
(args.output / 'finished').touch()
print('expanded', count, 'poses')
