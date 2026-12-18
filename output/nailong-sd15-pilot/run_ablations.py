"""Train one-factor variants against the retained Nailong adapter."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

from identity_workflow import DEV_SEEDS, ROOT, TRAINER_SHA, WEIGHTS, compare, replace_once
from pilot import PLAN

OUT = ROOT / 'ablation'
IDENTITY = ROOT / 'identity'
CONTROL = IDENTITY / 'more-name'
CONTROL_WEIGHTS_SHA = 'fc2ec4c70d783859ada65eecf9071b30d7be0bf61842d200b63e2e7f2838ee29'
CURATED = ROOT / 'curated-pilot'
CURATED_CONTROL_SHA = '0d6d1f4560534bcdc75300200aa8d08fd2d2186583dd74b2e951d4f8985174ca'
CURATED_METADATA_SHA = 'e7af050304d886167b48df41993599567c85ced03a6b3b6050a05229e8ae97a4'
FRESH = PLAN['generation_seeds']['basic'][4:8] + PLAN['generation_seeds']['basic'][16:20]
SETTINGS = {
    'unet-5e-5': {'unet_lr': 5e-5},
    'unet-2e-4': {'unet_lr': 2e-4},
    'text-5e-6': {'text_lr': 5e-6},
    'unet-rank16': {'unet_rank': 16},
}
BASELINE = {'unet_lr': 1e-4, 'text_lr': 1e-5, 'unet_rank': 8, 'text_rank': 8}
HIGH_TEXT_LR = {'text_lr': 3e-5}


def write_json(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def status(output, value):
    (output / 'stage').write_text(value + '\n', encoding='utf8')
    print(value, flush=True)


def train(label, changes, source, args_template, output_root=OUT):
    from identity_workflow import text_trainer

    run = output_root / label
    run.mkdir(exist_ok=True)
    settings = {**BASELINE, **changes}
    adapted = text_trainer(source, settings['text_lr'], text_rank=settings['text_rank'])
    # Keep the same inference checkpoints while omitting unused full-model
    # resume states so all ablations fit on the shared data disk.
    adapted = replace_once(adapted, 'accelerator.save_state(save_path)',
                           'Path(save_path).mkdir(parents=True, exist_ok=True)')
    trainer = run / 'trainer.py'
    compile(adapted, str(trainer), 'exec')
    trainer.write_text(adapted, encoding='utf8')
    args = args_template.copy()
    args[1] = str(trainer)
    for flag, value in {'--output_dir': run/'lora', '--rank': settings['unet_rank'],
                        '--learning_rate': settings['unet_lr']}.items():
        args[args.index(flag)+1] = str(value)
    write_json(run/'train_command.json', args)
    write_json(run/'settings.json', settings)
    if not (run/'lora'/WEIGHTS).is_file():
        start = perf_counter()
        with (run/'training.log').open('w', encoding='utf8') as log:
            subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        write_json(run/'training_time.json', {'wall_seconds': perf_counter()-start})


def curated_data(args_template):
    data = CURATED / 'data'
    metadata = (data / 'metadata.jsonl').read_bytes()
    assert Path(args_template[args_template.index('--train_data_dir') + 1]) == data
    assert hashlib.sha256(metadata).hexdigest() == CURATED_METADATA_SHA
    entries = [json.loads(line) for line in metadata.splitlines()]
    assert len(entries) == 30
    assert {entry['file_name'] for entry in entries} == {path.name for path in data.glob('*.png')}
    assert all(entry['text'][1:] == ['奶龙'] * 7 for entry in entries)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('curated', 'original'), default='curated')
    parser.add_argument('--only', choices=[*SETTINGS, 'text-3e-5', 'comparison'],
                        help='Run one group or compare all completed groups.')
    args = parser.parse_args()
    curated = args.dataset == 'curated'
    if not curated and args.only == 'text-3e-5':
        parser.error('The original text-3e-5 adapter is archived under identity/text-lr.')
    output = ROOT / 'curated-ablation' if curated else OUT
    control = CURATED / 'curated' if curated else CONTROL
    control_sha = CURATED_CONTROL_SHA if curated else CONTROL_WEIGHTS_SHA
    settings = {**SETTINGS, 'text-3e-5': HIGH_TEXT_LR} if curated else SETTINGS
    source = (ROOT / 'train_text_to_image_lora.py').read_text(encoding='utf8')
    assert hashlib.sha256((ROOT / 'train_text_to_image_lora.py').read_bytes()).hexdigest() == TRAINER_SHA
    assert hashlib.sha256((control / 'lora' / WEIGHTS).read_bytes()).hexdigest() == control_sha
    assert len(set(FRESH + DEV_SEEDS)) == 16
    args_template = json.loads((control / 'train_command.json').read_text(encoding='utf8'))
    plan = dict(prompt='奶龙', negative_prompt='', control=BASELINE, trials=settings,
                development_seeds=DEV_SEEDS, fresh_seeds=FRESH)
    if curated:
        data = curated_data(args_template)
        plan.update(training_data=str(data.relative_to(ROOT)), images_per_arm=30, steps=1200,
                    name_only_probability=0.875, training_seed=988, control_sha256=control_sha,
                    train_metadata_sha256=CURATED_METADATA_SHA, inference_safety_checker='off')
    else:
        plan['archived'] = {'text-3e-5': HIGH_TEXT_LR}
    output.mkdir(exist_ok=True)
    write_json(output / 'plan.json', plan)
    if args.only != 'comparison':
        selections = settings if args.only is None else {args.only: settings[args.only]}
        for label, changes in selections.items():
            status(output, f'training:{label}')
            train(label, changes, source, args_template, output_root=output)
        if args.only:
            status(output, f'trained:{args.only}')
            return
    status(output, 'inference')
    columns = [('control', control / 'lora'), *((label, output / label / 'lora') for label in settings)]
    if not curated:
        columns.append(('text-3e-5', IDENTITY / 'text-lr' / 'lora'))
    if not all((adapter / WEIGHTS).is_file() for _, adapter in columns):
        raise FileNotFoundError('One or more comparison weights are missing')
    compare(output / 'comparison', columns, DEV_SEEDS + FRESH, check_safety=not curated)
    status(output, 'complete')


if __name__ == '__main__':
    main()
