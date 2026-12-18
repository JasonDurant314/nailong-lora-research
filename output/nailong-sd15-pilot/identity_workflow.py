"""Matched SD 1.5 trials with the literal Chinese name as the sole prompt."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from pilot import PLAN, ROOT, WEIGHTS
from revise_pilot import GEN_OLD, NAME, evaluate

WORK = ROOT / 'identity'
ANCHOR = ROOT / 'revision' / 'name-mixed'
TRAINER_SHA = '3dcc88d582bb9f20d4e72278f0a76749a1190ed43a6521b2cdb297efa512136a'
DEV_SEEDS = PLAN['generation_seeds']['basic'][:4] + PLAN['generation_seeds']['novel'][:4]
TEST_SEEDS = [2814360311, 157508117, 1643918209, 933576124,
              3120420855, 670027161, 2188537634, 415092871]
CONFIRM_SEEDS = PLAN['generation_seeds']['basic'][8:16]
TEXT_LEARNING_RATE = 1e-5


def replace_once(script, before, after):
    if script.count(before) != 1:
        raise ValueError(f'Expected exactly one occurrence of {before!r}')
    return script.replace(before, after, 1)


def text_trainer(source, learning_rate=TEXT_LEARNING_RATE, text_rank=None):
    rank = 'args.rank' if text_rank is None else str(text_rank)
    script = replace_once(
        source, '    unet.add_adapter(unet_lora_config)\n',
        f'''    unet.add_adapter(unet_lora_config)
    # Preserve the baseline RNG stream when adding the text adapter.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        text_encoder.add_adapter(LoraConfig(
            r={rank}, lora_alpha={rank}, init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        ))
''')
    script = replace_once(
        script, 'cast_training_params(unet, dtype=torch.float32)',
        'cast_training_params([unet, text_encoder], dtype=torch.float32)')
    script = replace_once(
        script, '    lora_layers = filter(lambda p: p.requires_grad, unet.parameters())',
        f'''    unet_params = [p for p in unet.parameters() if p.requires_grad]
    text_params = [p for p in text_encoder.parameters() if p.requires_grad]
    if not text_params:
        raise RuntimeError("Text adapter added no trainable parameters")
    lora_layers = [
        dict(params=unet_params, lr=args.learning_rate),
        dict(params=text_params, lr={learning_rate}),
    ]
    logger.info("Text adapter parameters: %d", sum(p.numel() for p in text_params))''')
    script = replace_once(
        script, '        unet, optimizer, train_dataloader, lr_scheduler\n    )',
        '        unet, optimizer, train_dataloader, lr_scheduler\n    )\n'
        '    text_encoder = accelerator.prepare(text_encoder)')
    script = replace_once(script, '        unet.train()\n', '        unet.train()\n        text_encoder.train()\n')
    script = replace_once(script, 'with accelerator.accumulate(unet):',
                          'with accelerator.accumulate(unet, text_encoder):')
    # The original optimizer exhausts its parameter iterator before clipping.
    # Match that effective behavior so the experiment does not change clipping.
    script = replace_once(script, 'params_to_clip = lora_layers', 'params_to_clip = []')
    # The upstream hooks still save optimizer and RNG state. Include the text
    # adapter alongside U-Net adapter tensors in the portable LoRA weights.
    script, count = re.subn(
        r'(?m)^( +)unet_lora_layers=unet_lora_state_dict,$',
        r'\1unet_lora_layers=unet_lora_state_dict,\n'
        r'\1text_encoder_lora_layers=convert_state_dict_to_diffusers(\n'
        r'\1    get_peft_model_state_dict(unwrap_model(text_encoder))\n'
        r'\1),', script)
    if count != 2:
        raise ValueError('Unexpected number of LoRA save sites')
    return script


def stage(path, status):
    path.mkdir(parents=True, exist_ok=True)
    (path / 'stage').write_text(status + '\n', encoding='utf8')
    print(status, flush=True)


def train(run, *, text_adapter, data=None, steps=1200, resume=None, text_lr=TEXT_LEARNING_RATE):
    run.mkdir(parents=True, exist_ok=True)
    original = ROOT / 'train_text_to_image_lora.py'
    args = json.loads((ANCHOR / 'train_command.json').read_text())
    if hashlib.sha256(original.read_bytes()).hexdigest() != TRAINER_SHA:
        raise ValueError('Original training script differs from the known baseline')
    if text_adapter:
        name = 'text_adapter_trainer.py' if text_lr == TEXT_LEARNING_RATE else f'text_adapter_trainer_{text_lr:g}.py'
        trainer = WORK / name
        code = text_trainer(original.read_text(), text_lr)
        compile(code, str(trainer), 'exec')
        trainer.write_text(code)
        args[1] = str(trainer)
        (run / 'text_learning_rate.json').write_text(json.dumps({'learning_rate': text_lr}))
    for flag, value in {
        '--output_dir': run / 'lora',
        '--train_data_dir': data or ANCHOR / 'data',
        '--max_train_steps': steps,
    }.items():
        args[args.index(flag) + 1] = str(value)
    if resume:
        checkpoint = run / 'lora' / resume.name
        checkpoint.parent.mkdir(exist_ok=True)
        if not checkpoint.exists():
            checkpoint.symlink_to(resume, target_is_directory=True)
        args += ['--resume_from_checkpoint', checkpoint.name]
    (run / 'train_command.json').write_text(json.dumps(args, indent=2))
    if (run / 'lora' / WEIGHTS).is_file():
        return
    start = perf_counter()
    subprocess.run(args, cwd=ROOT, check=True)
    (run / 'training_time.json').write_text(json.dumps({'wall_seconds': perf_counter()-start}))


def compare(folder, candidates, seeds, scales=None, *, check_safety=True):
    tests = [(dict(id='NAME', text=GEN_OLD), seed) for seed in seeds]
    evaluate(folder, [(name, weights, NAME) for name, weights in candidates], tests,
             adapter_scales=scales, check_safety=check_safety)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', choices=[
        'text', 'more-name', 'longer', 'scale', 'holdout', 'text-lr', 'confirm', 'recheck',
    ])
    parser.add_argument('--parent', choices=['baseline', 'text', 'more-name', 'longer', 'text-lr'], default='baseline')
    parser.add_argument('--text-adapter', action='store_true',
                        help='The previously selected parent uses the text adapter.')
    parser.add_argument('--checkpoint', type=int, help='Checkpoint to validate in the holdout trial.')
    parser.add_argument('--scale', type=float, default=1.0, help='Selected adapter weight for holdout.')
    args = parser.parse_args()
    run = WORK / args.trial
    parent = ANCHOR if args.parent == 'baseline' else WORK / args.parent
    stage(run, 'inference' if args.trial in {'holdout', 'scale', 'confirm', 'recheck'} else 'training')
    if args.trial == 'text':
        train(run, text_adapter=True)
    elif args.trial == 'more-name':
        data = run / 'data'
        data.mkdir(exist_ok=True)
        entries = [json.loads(line) for line in (ANCHOR / 'data' / 'metadata.jsonl').read_text().splitlines()]
        for entry in entries:
            target = data / entry['file_name']
            if not target.exists():
                target.hardlink_to(ANCHOR / 'data' / entry['file_name'])
            entry['text'] = [entry['text'][0]] + [NAME] * 7
        (data / 'metadata.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in entries))
        train(run, text_adapter=args.text_adapter, data=data)
    elif args.trial == 'longer':
        config = json.loads((parent / 'train_command.json').read_text())
        data = Path(config[config.index('--train_data_dir') + 1])
        train(run, text_adapter=args.text_adapter, data=data, steps=2400,
              resume=parent / 'lora' / 'checkpoint-1200')
    elif args.trial == 'text-lr':
        config = json.loads((parent / 'train_command.json').read_text())
        data = Path(config[config.index('--train_data_dir') + 1])
        train(run, text_adapter=True, data=data, text_lr=3e-5)
    else:
        selected = parent / 'lora'
        if args.checkpoint:
            selected = selected / f'checkpoint-{args.checkpoint}'
        if args.trial == 'scale':
            compare(run / 'comparison', [('scale-1', selected), ('scale-1.2', selected)],
                    DEV_SEEDS, {'scale-1.2': 1.2})
        elif args.trial == 'holdout':
            if args.parent == 'baseline':
                raise ValueError('Choose a candidate for the holdout comparison')
            compare(run / 'comparison', [('baseline', ANCHOR / 'lora'),
                                         (args.parent, selected)], TEST_SEEDS, {args.parent: args.scale})
        else:
            columns = [('baseline', ANCHOR / 'lora'), ('more-name', WORK / 'more-name' / 'lora')]
            if args.parent == 'text-lr':
                columns.append((args.parent, selected))
            compare(run / 'comparison', columns, TEST_SEEDS if args.trial == 'recheck' else CONFIRM_SEEDS)
        stage(run, 'complete')
        return
    stage(run, 'inference')
    columns = [(args.parent, parent / 'lora'), (args.trial, run / 'lora')]
    if args.trial == 'longer':
        columns.insert(1, ('step-1800', run / 'lora' / 'checkpoint-1800'))
    compare(run / 'comparison', columns, DEV_SEEDS)
    stage(run, 'complete')


if __name__ == '__main__':
    main()
