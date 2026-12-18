import csv
import json
import sys
import zipfile
from pathlib import Path
from statistics import mean

ROOT = Path.cwd()
from analyze import agreement, load_csv

packet = ROOT / 'output/人工复评_样例增强/组织者保留'
mapping = {row['image_id']: row for row in load_csv(packet / '匿名映射与复评范围.csv')}
assert len(mapping) == len({row['original_image_id'] for row in mapping.values()}) == 40
original = {}
for file in (ROOT / '人工测评').iterdir():
    if file.suffix == '.zip':
        with zipfile.ZipFile(file) as archive:
            member, = [name for name in archive.namelist() if name.endswith('.csv')]
            rows = list(csv.DictReader(archive.read(member).decode('utf-8-sig').splitlines()))
    elif file.suffix == '.csv':
        rows = load_csv(file)
    else:
        continue
    rater, = {row['rater_id'] for row in rows}
    original[rater] = {row['image_id']: row for row in rows}

source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / '人工测评/质量复评原始评分'
current = {}
fields = [('quality', 'quality', 5), ('fidelity', 'fidelity', 5),
          ('failure', 'failure_flag', 2), ('naiwa', 'naiwa_similarity', 5),
          *((f'check_{i}', f'check_{i}_score', 2) for i in (1, 2, 3))]
for file in sorted(source.glob('*质量复评*csv')):
    rows = load_csv(file)
    rater, = {row['rater_id'] for row in rows}
    assert rater not in current
    assert len(rows) == 40 and {row['image_id'] for row in rows} == set(mapping)
    assert all(row['round1_complete'] == '1' for row in rows)
    assert all((row['round2_complete'] == '1') == (mapping[row['image_id']]['naiwa'] == '1') for row in rows)
    for row in rows:
        match = original[rater][mapping[row['image_id']]['original_image_id']]
        assert row['prompt'] == match['prompt']
        for marker, field, levels in fields:
            selected = bool(mapping[row['image_id']][marker]) and mapping[row['image_id']][marker] != '0'
            if marker == 'naiwa' and selected:
                assert row['naiwa_applicable'] in ('0', '1')
                if row['naiwa_applicable'] == '0':
                    assert not row[field]
                    continue
            assert bool(row[field]) == selected, (row['image_id'], marker, row[field], mapping[row['image_id']][marker])
            if selected:
                assert int(row[field]) in (range(1, 6) if levels == 5 else range(2))
    current[rater] = {row['image_id']: row for row in rows}

def scores(code, field, revised):
    old_code = mapping[code]['original_image_id']
    group = [current[rater][code][field] if revised else original[rater][old_code][field]
             for rater in current]
    return [int(value) for value in group if value]

def summary(data, levels):
    result = agreement(data, levels, levels == 5, False)
    units = [values for image in data for values in image]
    result['range_ge_3'] = sum(len(unit) >= 2 and max(unit) - min(unit) >= 3 for unit in units)
    result['unanimous'] = sum(len(unit) == len(current) and len(set(unit)) == 1 for unit in units)
    result['valid_ratings'] = sum(map(len, units))
    return result

report = {'raters': list(current), 'metrics': {}}
for label, assignments in (
    ('quality_without_anchors', fields[:1]), ('quality_all', fields[:1]),
    ('fidelity', fields[1:2]), ('failure', fields[2:3]),
    ('naiwa', fields[3:4]), ('checks', fields[4:]),
):
    units = {code: [field for marker, field, _ in assignments if row[marker] and row[marker] != '0']
             for code, row in mapping.items() if label != 'quality_without_anchors' or row['quality_anchor'] == '0'}
    report['metrics'][label] = {
        round_name: summary([[scores(code, field, revised) for field in selected] for code, selected in units.items() if selected], assignments[0][2])
        for round_name, revised in [('initial', False), ('reassessment', True)]
    }
    report['metrics'][label]['overlap'] = [mapping[code]['original_image_id'] for code, selected in units.items() if selected and mapping[code]['quality_anchor'] == '1']

report['quality_by_rater'] = {rater: [mean(int(original[rater][row['original_image_id']]['quality']) for row in mapping.values() if row['quality_anchor'] == '0'), mean(int(current[rater][code]['quality']) for code, row in mapping.items() if row['quality_anchor'] == '0')] for rater in current}
matched_naiwa = [(code, [rater for rater in current if current[rater][code]['naiwa_similarity']])
                 for code, row in mapping.items() if row['naiwa'] == '1']
report['naiwa_matched_pairs_initial'] = summary([
    [[int(original[rater][mapping[code]['original_image_id']]['naiwa_similarity']) for rater in raters]]
    for code, raters in matched_naiwa
], 5)
report['highest_naiwa_reassessment_image_mean'] = max(
    mean(scores(code, 'naiwa_similarity', True)) for code, _ in matched_naiwa)
print(json.dumps(report, indent=2))
