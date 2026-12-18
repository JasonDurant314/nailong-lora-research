"""Train the 100% detailed-caption variant, then generate name-only samples."""

import hashlib
import json

from identity_workflow import ROOT, TRAINER_SHA, WEIGHTS
from revise_pilot import GEN_OLD, NAME, evaluate
from run_ablations import HIGH_TEXT_LR, curated_data, status, train, write_json

PREVIOUS = ROOT / 'curated-followup'
OUT = ROOT / 'curated-caption-100'


def main():
    previous = json.loads((PREVIOUS / 'plan.json').read_text(encoding='utf8'))
    prior_train = json.loads((PREVIOUS / 'caption-25/train_command.json').read_text(encoding='utf8'))
    args = json.loads((ROOT / 'curated-ablation/text-3e-5/train_command.json').read_text(encoding='utf8'))
    original = curated_data(args)
    for flag in ('--train_data_dir', '--output_dir'):
        assert flag in args and flag in prior_train
    assert args[:1] == prior_train[:1]
    source = (ROOT / 'train_text_to_image_lora.py').read_bytes()
    assert hashlib.sha256(source).hexdigest() == TRAINER_SHA
    development = previous['development_seeds']
    fresh = previous['fresh_seeds']
    seeds = development + fresh
    assert len(seeds) == len(set(seeds)) == 32
    assert previous['cfg']['caption-25'] == 7.5
    OUT.mkdir(exist_ok=True)
    variant = OUT / 'data'
    variant.mkdir(exist_ok=True)
    entries = [json.loads(line) for line in (PREVIOUS / 'caption-25-data/metadata.jsonl').read_bytes().splitlines()]
    assert {entry['file_name'] for entry in entries} == {path.name for path in original.glob('*.png')}
    for entry in entries:
        assert entry['text'][0] == entry['text'][1] and entry['text'][2:] == [NAME] * 6
        target = variant / entry['file_name']
        if not target.exists():
            target.hardlink_to(original / target.name)
        assert target.samefile(original / target.name)
        entry['text'] = [entry['text'][0]] * 8
    metadata = variant / 'metadata.jsonl'
    metadata.write_text(''.join(json.dumps(entry, ensure_ascii=False) + '\n' for entry in entries), encoding='utf8')
    prior_train[prior_train.index('--train_data_dir') + 1] = str(variant)
    write_json(OUT / 'plan.json', dict(
        prompt=NAME, negative_prompt='', cfg=7.5, descriptive_caption_probability=1.0,
        text_lr=HIGH_TEXT_LR['text_lr'], images=len(entries), training_steps=1200,
        development_seeds=development, fresh_seeds=fresh,
        baseline='../curated-followup/caption-25', metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
    ))
    status(OUT, 'training:caption-100')
    train('caption-100', HIGH_TEXT_LR, source.decode('utf8'), prior_train, output_root=OUT)
    status(OUT, 'inference')
    label = 'caption-100'
    tests = [(dict(id='NAME', text=GEN_OLD), seed) for seed in seeds]
    weights = OUT / label / 'lora'
    evaluate(OUT / 'comparison', [(label, weights, NAME)], tests,
             check_safety=False, guidance_scales={label: 7.5})
    assert (weights / WEIGHTS).is_file()
    status(OUT, 'complete')


if __name__ == '__main__':
    main()
