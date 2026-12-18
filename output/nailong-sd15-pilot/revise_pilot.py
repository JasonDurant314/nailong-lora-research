"""Run a matched prompt diagnostic and a caption-only SD 1.5 training comparison."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from pilot import BASE, PLAN, RESOLUTION, ROOT, TRAIN, WEIGHTS

REV = ROOT / 'revision'
OLD = 'a nlchar 3D cartoon character'
NEW = 'a nlchar 3D cartoon dragon'
GEN_OLD = 'a nlchar cartoon character'
NAME = '奶龙'


def set_stage(name):
    (REV / 'stage').write_text(name + '\n')
    print(name, flush=True)


def named_caption(details):
    body = ['small chubby yellow cartoon dinosaur', 'round head']
    if 'full body' in details:
        body.extend(['cream-colored belly', 'short arms and legs'])
    elif 'upper body' in details and 'rear three-quarter' not in details:
        body.append('cream-colored belly')
    if not any(term in details for term in ('eyes closed', 'face turned away')):
        body.append('round green eyes')
    return f"{NAME}, a {', '.join(body)}, softly lit 3D animated-film style{details}"


def retrain(destination, describe, mix_name=False):
    destination.mkdir(exist_ok=True)
    data = destination / 'data'
    data.mkdir(exist_ok=True)
    entries = []
    for line in (ROOT / 'data' / 'metadata.jsonl').read_text().splitlines():
        entry = json.loads(line)
        assert entry['text'].startswith(OLD)
        full_caption = describe(entry['text'][len(OLD):])
        entry['text'] = [full_caption, full_caption, NAME, NAME, NAME] if mix_name else full_caption
        image = Path(entry['file_name'])
        assert image.name == str(image)
        target = data / image
        if not target.exists():
            os.link(ROOT / 'data' / image, target)
        entries.append(entry)
    assert len(entries) == 30
    if describe is named_caption:
        from transformers import CLIPTokenizer

        tokenizer = CLIPTokenizer.from_pretrained(BASE / 'tokenizer')
        lengths = [len(tokenizer.encode(row['text'][0] if mix_name else row['text'])) for row in entries]
        print('Name token IDs:', tokenizer.encode(NAME, add_special_tokens=False), flush=True)
        print('Longest training caption:', max(lengths), 'tokens', flush=True)
        assert max(lengths) <= tokenizer.model_max_length, 'A named caption would be truncated'
    (data / 'metadata.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in entries), encoding='utf8')

    dest = destination / 'lora'
    args = json.loads((ROOT / 'logs' / 'train_command.json').read_text())
    changes = {
        '--train_data_dir': str(data),
        '--output_dir': str(dest),
        '--max_train_steps': '1200',
        '--checkpointing_steps': '600',
    }
    for flag, value in changes.items():
        args[args.index(flag) + 1] = value
    (destination / 'train_command.json').write_text(json.dumps(args, indent=2), encoding='utf8')
    if not (dest / WEIGHTS).exists():
        start = perf_counter()
        subprocess.run(args, cwd=ROOT, check=True)
        (destination / 'training_time.json').write_text(json.dumps({'wall_seconds': perf_counter() - start}))


def evaluate(folder, columns, tests, adapter_scales=None, *, check_safety=True, guidance_scales=None):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from PIL import Image, ImageDraw, ImageFont

    folder.mkdir(exist_ok=True)
    checker_args = {} if check_safety else {'safety_checker': None, 'requires_safety_checker': False}
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE, variant='fp16', torch_dtype=torch.float16, use_safetensors=True, **checker_args).to('cuda')
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    rows = []
    for label, adapter, prompt_form in columns:
        scale = (adapter_scales or {}).get(label, PLAN['lora_scale'])
        guidance = (guidance_scales or {}).get(label, PLAN['cfg'])
        if adapter is not None:
            pipe.load_lora_weights(adapter, weight_name=WEIGHTS, adapter_name='pilot')
            pipe.set_adapters('pilot', adapter_weights=scale)
        for prompt, seed in tests:
            text = prompt['text'].replace(GEN_OLD, prompt_form, 1)
            filename = f"{label}_{prompt['id']}_{seed}.png"
            target = folder / filename
            result = pipe(text, negative_prompt=PLAN['negative_prompt'], height=RESOLUTION,
                          width=RESOLUTION, generator=torch.Generator(device='cuda').manual_seed(seed),
                          num_inference_steps=PLAN['inference_steps'], guidance_scale=guidance)
            result.images[0].save(target)
            rows.append(dict(column=label, prompt_id=prompt['id'], seed=seed, text=text,
                             lora_scale=scale if adapter is not None else 0, cfg=guidance,
                             filtered=int(bool(result.nsfw_content_detected and result.nsfw_content_detected[0])),
                             file=filename))
            print('Generated', folder.name, filename, flush=True)
        if adapter is not None:
            pipe.unload_lora_weights()

    with (folder / 'manifest.csv').open('w', newline='', encoding='utf8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    index = {(row['column'], row['prompt_id'], row['seed']): row for row in rows}
    size = 180
    font = ImageFont.load_default(size=15)
    for offset in range(0, len(tests), 8):
        group = tests[offset:offset+8]
        board = Image.new('RGB', (108 + size*len(columns), 38 + size*len(group)), 'white')
        draw = ImageDraw.Draw(board)
        for col, (label, _, _) in enumerate(columns):
            draw.text((110+col*size, 12), label, fill='#17263a', font=font)
        for row, (prompt, seed) in enumerate(group):
            y = 38 + row*size
            draw.text((8, y+65), prompt['id'], fill='#17263a', font=font)
            draw.text((8, y+90), str(seed), fill='#17263a', font=font)
            for col, (label, _, _) in enumerate(columns):
                entry = index[label, prompt['id'], seed]
                xy = (108+col*size+4, y+4)
                with Image.open(folder / entry['file']) as image:
                    board.paste(image.resize((size-8, size-8), Image.Resampling.LANCZOS), xy)
                if entry['filtered']:
                    draw.text((xy[0]+12, xy[1]+12), 'Filtered', fill='white', font=font)
        board.save(folder / f'comparison-{offset//8+1}.jpg', quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['diagnose', 'retrain', 'name-only', 'name-mixed'])
    mode = parser.parse_args().mode
    REV.mkdir(exist_ok=True)
    if mode == 'diagnose':
        set_stage('diagnostic')
        tests = [(prompt, seed) for prompt in PLAN['prompts'][:2]
                 for seed in PLAN['generation_seeds']['basic'][:4]]
        columns = [('base-character', None, GEN_OLD), ('base-dragon', None, NEW),
                   ('old-600-character', TRAIN, GEN_OLD), ('old-600-dragon', TRAIN, NEW)]
        evaluate(REV / 'diagnostic', columns, tests)
        set_stage('diagnostic-complete')
    elif mode == 'retrain':
        set_stage('retraining')
        retrain(REV, lambda details: NEW + details)
        set_stage('comparison')
        seed_limit = {'basic': 4, 'novel': 2}
        tests = [(prompt, seed) for prompt in PLAN['prompts']
                 for seed in PLAN['generation_seeds'][prompt['test']][:seed_limit[prompt['test']]]]
        columns = [('base', None, NEW), ('old-600', TRAIN, NEW),
                   ('dragon-600', REV / 'lora' / 'checkpoint-600', NEW),
                   ('dragon-1200', REV / 'lora', NEW)]
        evaluate(REV / 'comparison', columns, tests)
        set_stage('complete')
    else:
        set_stage(f'{mode}-training')
        destination = REV / mode
        mix_name = mode == 'name-mixed'
        retrain(destination, named_caption, mix_name=mix_name)
        set_stage(f'{mode}-generation')
        seeds = PLAN['generation_seeds']['basic'][:4] + PLAN['generation_seeds']['novel'][:4]
        tests = [(dict(id='NAME', text=GEN_OLD), seed) for seed in seeds]
        columns = [('base', None, NAME),
                   ('name-600', destination / 'lora' / 'checkpoint-600', NAME),
                   ('name-1200', destination / 'lora', NAME)]
        if mix_name:
            columns.insert(1, ('detail-1200', REV / 'name-only' / 'lora', NAME))
        evaluate(destination / 'comparison', columns, tests)
        set_stage(f'{mode}-complete')


if __name__ == '__main__':
    main()
