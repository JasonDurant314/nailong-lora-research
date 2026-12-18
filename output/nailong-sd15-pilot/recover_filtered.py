"""Recreate the curated-pilot and ablation outputs before safety filtering."""

import csv
import hashlib
import json

from PIL import Image

from identity_workflow import ROOT
from revise_pilot import GEN_OLD, NAME, evaluate
from run_ablations import CONTROL, IDENTITY, SETTINGS


def read_csv(path):
    with path.open(encoding='utf8', newline='') as file:
        return list(csv.DictReader(file))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def regenerate(experiment, checkpoints):
    previous = experiment / 'comparison'
    raw = experiment / 'comparison-raw'
    records = read_csv(previous / 'manifest.csv')
    plan = json.loads((experiment / 'plan.json').read_text(encoding='utf8'))
    seeds = plan['development_seeds'] + plan['fresh_seeds']
    assert {row['text'] for row in records} == {NAME}
    assert {float(row['lora_scale']) for row in records} == {1.0}
    assert len(records) == len(checkpoints)*len(seeds)
    tests = [(dict(id='NAME', text=GEN_OLD), seed) for seed in seeds]
    evaluate(raw, [(label, adapter, NAME) for label, adapter in checkpoints],
             tests, check_safety=False)

    old = {row['file']: row for row in records}
    rewrites = read_csv(raw / 'manifest.csv')
    assert {row['file'] for row in rewrites} == set(old)
    for row in rewrites:
        file = row['file']
        row['originally_filtered'] = old[file]['filtered']
        row['safety_checker'] = 'off'
        if old[file]['filtered'] == '0':
            assert digest(raw / file) == digest(previous / file), f'Nonfiltered control changed: {file}'
        with Image.open(raw / file) as image:
            row['blank'] = int(image.convert('RGB').getbbox() is None)
    with (raw / 'manifest.csv').open('w', encoding='utf8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rewrites[0]))
        writer.writeheader()
        writer.writerows(rewrites)
    recovered = sum(row['originally_filtered'] == '1' and row['blank'] == 0 for row in rewrites)
    print(f'{experiment.name}: {len(rewrites)} outputs, {recovered} recovered', flush=True)


def main():
    curated = ROOT / 'curated-pilot'
    ablation = ROOT / 'ablation'
    regenerate(curated, [('control', CONTROL / 'lora'), ('curated', curated / 'curated/lora')])
    regenerate(ablation, [('control', CONTROL / 'lora'),
                          *((label, ablation / label / 'lora') for label in SETTINGS),
                          ('text-3e-5', IDENTITY / 'text-lr/lora')])


if __name__ == '__main__':
    main()
