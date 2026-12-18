"""Compare subject-focused image selection under the retained settings."""

import hashlib
import json
import random

from identity_workflow import DEV_SEEDS, ROOT, TRAINER_SHA, WEIGHTS, compare
from run_ablations import BASELINE, CONTROL, CONTROL_WEIGHTS_SHA, train, write_json

WORK = ROOT / 'curated-pilot'
TEST_SEEDS = random.Random(20261204).sample(range(2**32), 8)


def run():
    WORK.mkdir(exist_ok=True)
    source = ROOT / 'train_text_to_image_lora.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == TRAINER_SHA
    assert hashlib.sha256((CONTROL / 'lora' / WEIGHTS).read_bytes()).hexdigest() == CONTROL_WEIGHTS_SHA
    data = WORK / 'data'
    entries = [json.loads(line) for line in (data / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
    assert len({row['file_name'] for row in entries}) == 30
    assert {f.name for f in data.glob('*.png')} == {row['file_name'] for row in entries}
    assert all(row['text'][1:] == ['奶龙'] * 7 for row in entries)
    assert len(set(TEST_SEEDS + DEV_SEEDS)) == 16

    plan = dict(prompt='奶龙', negative_prompt='', images_per_arm=30, steps=1200,
                name_only_probability=0.875, hyperparameters=BASELINE, change='training image selection',
                development_seeds=DEV_SEEDS, fresh_seeds=TEST_SEEDS)
    write_json(WORK / 'plan.json', plan)
    args = json.loads((CONTROL / 'train_command.json').read_text())
    args[args.index('--train_data_dir')+1] = str(data)
    print('training', flush=True)
    train('curated', {}, source.read_text(encoding='utf8'), args, output_root=WORK)
    print('inference', flush=True)
    compare(WORK / 'comparison', [('control', CONTROL / 'lora'), ('curated', WORK / 'curated/lora')],
            DEV_SEEDS + TEST_SEEDS)
    (WORK / 'finished').touch()
    print('complete', flush=True)


if __name__ == '__main__':
    run()
