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
FRESH = PLAN['generation_seeds']['basic'][4:8] + PLAN['generation_seeds']['basic'][16:20]
SETTINGS = {
    'unet-5e-5': {'unet_lr': 5e-5},
    'unet-2e-4': {'unet_lr': 2e-4},
    'text-5e-6': {'text_lr': 5e-6},
    'unet-rank16': {'unet_rank': 16},
}
BASELINE = {'unet_lr': 1e-4, 'text_lr': 1e-5, 'unet_rank': 8, 'text_rank': 8}


def write_json(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def status(value):
    (OUT / 'stage').write_text(value + '\n', encoding='utf8')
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=[*SETTINGS, 'comparison'],
                        help='Run one group or compare all completed groups.')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    source_path = ROOT/'train_text_to_image_lora.py'
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == TRAINER_SHA
    assert hashlib.sha256((CONTROL/'lora'/WEIGHTS).read_bytes()).hexdigest() == CONTROL_WEIGHTS_SHA
    assert len(set(FRESH + DEV_SEEDS)) == 16
    args_template = json.loads((CONTROL/'train_command.json').read_text())
    write_json(OUT/'plan.json', dict(prompt='奶龙', negative_prompt='', control=BASELINE,
                                    trials=SETTINGS, archived={'text-3e-5': {'text_lr': 3e-5}},
                                    development_seeds=DEV_SEEDS, fresh_seeds=FRESH))
    if args.only != 'comparison':
        selections = SETTINGS if args.only is None else {args.only: SETTINGS[args.only]}
        for label, changes in selections.items():
            status(f'training:{label}')
            train(label, changes, source_path.read_text(encoding='utf8'), args_template)
        if args.only:
            status(f'trained:{args.only}')
            return
    status('inference')
    columns = [('control', CONTROL/'lora'), *((label, OUT/label/'lora') for label in SETTINGS),
               ('text-3e-5', IDENTITY/'text-lr'/'lora')]
    if not all((adapter/WEIGHTS).is_file() for _, adapter in columns):
        raise FileNotFoundError('One or more comparison weights are missing')
    compare(OUT/'comparison', columns, DEV_SEEDS + FRESH)
    status('complete')


if __name__ == '__main__':
    main()
