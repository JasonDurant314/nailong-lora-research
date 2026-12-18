"""Test CFG and caption mix independently against the best curated adapter."""

import hashlib
import json
import random

from identity_workflow import ROOT, TRAINER_SHA, WEIGHTS
from pilot import PLAN
from revise_pilot import GEN_OLD, NAME, evaluate
from run_ablations import FRESH, DEV_SEEDS, HIGH_TEXT_LR, curated_data, status, train, write_json

OUT = ROOT / 'curated-followup'
CONTROL = ROOT / 'curated-ablation/text-3e-5'
CONTROL_SHA = '32ce3d764048258a772332f98d1f154e3001a1b89c9855cc8e37d37ec19c1d43'
CFG = {'control': 7.5, 'cfg-5': 5.0, 'cfg-6': 6.0, 'caption-25': 7.5}


def caption_data(original):
    variant = OUT / 'caption-25-data'
    variant.mkdir(exist_ok=True)
    entries = [json.loads(line) for line in (original / 'metadata.jsonl').read_bytes().splitlines()]
    for entry in entries:
        name = entry['file_name']
        target = variant / name
        if not target.exists():
            target.hardlink_to(original / name)
        assert target.samefile(original / name)
        entry['text'] = [entry['text'][0]] * 2 + [NAME] * 6
    (variant / 'metadata.jsonl').write_text(
        ''.join(json.dumps(entry, ensure_ascii=False) + '\n' for entry in entries), encoding='utf8')
    return variant


def main():
    assert hashlib.sha256((CONTROL / 'lora' / WEIGHTS).read_bytes()).hexdigest() == CONTROL_SHA
    assert PLAN['cfg'] == CFG['control'] and PLAN['negative_prompt'] == ''
    source = (ROOT / 'train_text_to_image_lora.py').read_bytes()
    assert hashlib.sha256(source).hexdigest() == TRAINER_SHA
    args = json.loads((CONTROL / 'train_command.json').read_text(encoding='utf8'))
    original = curated_data(args)
    development = DEV_SEEDS + FRESH
    published = json.loads((ROOT / 'curated-pilot/plan.json').read_text(encoding='utf8'))
    used = set(development + published['fresh_seeds'])
    for suite in PLAN['generation_seeds'].values():
        used.update(suite)
    held_out = random.Random(202612041434).sample(range(2**32), 16)
    assert not used.intersection(held_out)

    OUT.mkdir(exist_ok=True)
    variant = caption_data(original)
    args[args.index('--train_data_dir') + 1] = str(variant)
    plan = dict(prompt=NAME, negative_prompt='', text_lr=HIGH_TEXT_LR['text_lr'],
                development_seeds=development, fresh_seeds=held_out, cfg=CFG,
                descriptive_caption_probability={'control': 0.125, 'caption-25': 0.25},
                content_images=30, training_steps=1200, control_weights_sha256=CONTROL_SHA,
                caption_variation='Same 30 PNGs and same detailed caption. 2 descriptions + 6 name-only entries.')
    write_json(OUT / 'plan.json', plan)
    status(OUT, 'training:caption-25')
    train('caption-25', HIGH_TEXT_LR, source.decode('utf8'), args, output_root=OUT)

    status(OUT, 'inference')
    columns = [(label, OUT / 'caption-25/lora' if label == 'caption-25' else CONTROL / 'lora', NAME)
               for label in CFG]
    tests = [(dict(id='NAME', text=GEN_OLD), seed) for seed in development + held_out]
    evaluate(OUT / 'comparison', columns, tests, check_safety=False, guidance_scales=CFG)
    status(OUT, 'complete')


if __name__ == '__main__':
    main()
