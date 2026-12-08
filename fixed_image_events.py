#!/usr/bin/env python3
"""Read fixed eight-image proof objects without using search logs or results.

The records in constants.json specify input pixels and claimed partitions.
Claims are verification targets, not trusted PASS flags. Each consumer must
recompute its own spectral and objective bounds.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONSTANTS = ROOT / 'proof_minimal' / 'constants.json'
EVENT_IDS = (7313, 7428, 7524)
ALPHABET = '0123456789ABCDEFG'


def load_fixed_image_events(constants_path: Path = DEFAULT_CONSTANTS) -> list[dict]:
    """Return the three fixed source events, ordered by published record id."""
    data = json.loads(Path(constants_path).read_text(encoding='utf-8'))
    if data.get('format') != 'coalition-finite-proof-1':
        raise ValueError('Unsupported fixed-proof constant format')
    candidates = list(data['query_records']) + list(data['additional_image_events'])
    records = {}
    for item in candidates:
        raw_id = str(item['record'])
        key = int(raw_id[5:]) if raw_id.startswith('image') else int(raw_id)
        if key not in EVENT_IDS:
            continue
        if key in records:
            raise ValueError(f'Duplicate fixed source record: {key}')
        strings = item['pixels_base17']
        indices = item['indices']
        if item['protocol'] != 'L' or len(strings) != 8:
            raise ValueError(f'Expected an eight-image protocol-L source: {key}')
        if len(indices) != 8 or len(set(indices)) != 8:
            raise ValueError(f'Invalid source indices: {key}')
        if any(len(s) != 64 or any(c not in ALPHABET for c in s) for s in strings):
            raise ValueError(f'Invalid exact pixel encoding: {key}')
        images = [[[ALPHABET.index(s[8*y+x]) for x in range(8)]
                   for y in range(8)] for s in strings]
        common = item['common_partition']
        grand = item.get('source_grand_partition', item.get('grand_partition'))
        for target in (common, grand):
            if (not isinstance(target, list) or len(target) != 8
                    or target[0] != 0 or set(target) != {0, 1}):
                raise ValueError(f'Invalid claimed partition: {key}')
        if common == grand:
            raise ValueError(f'Fixed source does not claim a reversal: {key}')
        records[key] = {'trial': key, 'indices': list(indices), 'protocol': 'L',
                        'images': images, 'A': list(common), 'B': list(grand)}
    if set(records) != set(EVENT_IDS):
        raise ValueError(f'Missing fixed source record(s): {set(EVENT_IDS)-set(records)}')
    return [records[k] for k in EVENT_IDS]
