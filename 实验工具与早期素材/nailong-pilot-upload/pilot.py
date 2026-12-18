"""Train one SD 1.5 LoRA pilot and export matched checkpoint previews."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'experiment.json').read_text(encoding='utf8'))
REVISION = '451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
BASE = ROOT / 'sd15'
TRAIN = ROOT / 'lora'
LOGS = ROOT / 'logs'
WEIGHTS = 'pytorch_lora_weights.safetensors'
RESOLUTION = PLAN['resolution']


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(
        PLAN['base'], revision=REVISION, local_dir=BASE, max_workers=4,
        allow_patterns=[
            'model_index.json', '*/*.json', 'tokenizer/merges.txt',
            '*/model.fp16.safetensors', '*/diffusion_pytorch_model.fp16.safetensors',
            'text_encoder/model.safetensors',
        ],
    )
    (LOGS / 'base_revision.txt').write_text(REVISION + '\n')


def train():
    import torch

    if (TRAIN / WEIGHTS).is_file():
        return
    assert torch.cuda.is_available(), 'CUDA is unavailable in the training environment'
    print(f'{torch.cuda.get_device_name(0)}; torch={torch.__version__}; CUDA={torch.version.cuda}')
    checkpoints = PLAN['checkpoints']
    assert checkpoints == list(range(checkpoints[0], PLAN['max_train_steps']+1, checkpoints[0]))
    records = [json.loads(line) for line in (ROOT / 'data' / 'metadata.jsonl').read_text().splitlines()]
    assert [Path(row['file_name']).stem for row in records] == PLAN['pilot']['image_ids']
    args = [
        sys.executable, str(ROOT / 'train_text_to_image_lora.py'),
        '--pretrained_model_name_or_path', str(BASE), '--variant', 'fp16',
        '--train_data_dir', str(ROOT / 'data'), '--caption_column', 'text',
        '--resolution', str(RESOLUTION), '--center_crop', '--mixed_precision', 'fp16',
        '--train_batch_size', str(PLAN['effective_batch_size']), '--gradient_accumulation_steps', '1',
        '--rank', str(PLAN['rank']), '--learning_rate', str(PLAN['learning_rate']),
        '--lr_scheduler', PLAN['lr_scheduler'], '--lr_warmup_steps', '0',
        '--max_train_steps', str(PLAN['max_train_steps']), '--checkpointing_steps', str(checkpoints[0]),
        '--output_dir', str(TRAIN), '--seed', str(PLAN['pilot']['train_seed']), '--report_to', 'tensorboard',
    ]
    (LOGS / 'train_command.json').write_text(json.dumps(args, indent=2))
    start = perf_counter()
    subprocess.run(args, check=True, cwd=ROOT)
    elapsed = perf_counter() - start
    (LOGS / 'training_time.json').write_text(json.dumps({'wall_seconds': elapsed}, indent=2))


def generate():
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from PIL import Image, ImageDraw, ImageFont

    target = ROOT / 'samples'
    target.mkdir(exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(BASE, variant='fp16', torch_dtype=torch.float16,
                                                   use_safetensors=True).to('cuda')
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    runs = [('base', None)] + [
        (f'step-{step}', TRAIN if step == PLAN['max_train_steps'] else TRAIN / f'checkpoint-{step}')
        for step in PLAN['checkpoints']
    ]
    rows = []
    start = perf_counter()
    for label, adapter in runs:
        if adapter is not None:
            pipe.load_lora_weights(adapter, weight_name=WEIGHTS, adapter_name='pilot')
            pipe.set_adapters('pilot', adapter_weights=PLAN['lora_scale'])
        for prompt in PLAN['prompts']:
            for seed in PLAN['generation_seeds'][prompt['test']][:2]:
                file = f"{label}_{prompt['id']}_{seed}.png"
                out = target / file
                if not out.exists():
                    generator = torch.Generator(device='cuda').manual_seed(seed)
                    result = pipe(prompt['text'], negative_prompt=PLAN['negative_prompt'],
                                  height=RESOLUTION, width=RESOLUTION, generator=generator,
                                  num_inference_steps=PLAN['inference_steps'], guidance_scale=PLAN['cfg'])
                    result.images[0].save(out)
                rows.append(dict(model=label, prompt=prompt['id'], seed=seed, file=file))
                print('Generated', file, flush=True)
        if adapter is not None:
            pipe.unload_lora_weights()

    with (target / 'manifest.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    index = {(row['model'], row['prompt'], row['seed']): row['file'] for row in rows}
    tests = [(prompt['id'], seed) for prompt in PLAN['prompts']
             for seed in PLAN['generation_seeds'][prompt['test']][:2]]
    tile = 200
    font = ImageFont.load_default(size=16)
    for part, selected in enumerate((tests[:4], tests[4:]), 1):
        board = Image.new('RGB', (108 + tile*len(runs), 39 + tile*len(selected)), '#ffffff')
        draw = ImageDraw.Draw(board)
        for col, (label, _) in enumerate(runs):
            draw.text((108 + col*tile + 5, 13), label, fill='#17263a', font=font)
        for row, (prompt, seed) in enumerate(selected):
            y = 39 + row*tile
            draw.text((7, y+70), prompt, fill='#17263a', font=font)
            draw.text((7, y+96), str(seed), fill='#17263a', font=font)
            for col, (label, _) in enumerate(runs):
                with Image.open(target / index[label, prompt, seed]) as image:
                    tile_image = image.resize((tile-8, tile-8), Image.Resampling.LANCZOS)
                    board.paste(tile_image, (108+col*tile+4, y+4))
        board.save(target / f'comparison-{part}.jpg', quality=92)
    (LOGS / 'generation_time.json').write_text(json.dumps({'wall_seconds': perf_counter()-start}, indent=2))


if __name__ == '__main__':
    commands = dict(download=download, train=train, generate=generate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=commands.keys())
    commands[parser.parse_args().stage]()
