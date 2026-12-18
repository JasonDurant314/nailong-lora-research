"""Rebuild the local training data and review files from curated originals."""

import csv
import hashlib
import html
import json
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parent
SIZE = 512
MATTE = (246, 246, 246)
PRESETS = {
    'exposure': dict(scale=1, dx=0, dy=0, brightness=1.04, contrast=0.98),
    'framing': dict(scale=0.93, dx=13, dy=-9, brightness=1, contrast=1),
}


def csv_file(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(image, scale=1, dx=0, dy=0, brightness=1, contrast=1):
    rgba = image.convert('RGBA')
    if rgba.getchannel('A').getextrema()[0] == 0:
        rgba = rgba.crop(rgba.getchannel('A').getbbox())
    ratio = scale * min(448 / rgba.width, 448 / rgba.height, 1)
    fitted = rgba.resize(tuple(max(1, round(side * ratio)) for side in rgba.size),
                         Image.Resampling.LANCZOS)
    foreground = ImageEnhance.Brightness(fitted.convert('RGB')).enhance(brightness)
    foreground = ImageEnhance.Contrast(foreground).enhance(contrast)
    x = (SIZE - fitted.width) // 2 + dx
    y = (SIZE - fitted.height) // 2 + dy
    assert 0 <= x <= SIZE - fitted.width and 0 <= y <= SIZE - fitted.height
    board = Image.new('RGB', (SIZE, SIZE), MATTE)
    board.paste(foreground, (x, y), fitted.getchannel('A'))
    return board


def caption(row):
    details = [row['pose'], row['framing'], row['view'] + ' view', row['expression']]
    if row['prop'] != 'none':
        details.append(row['prop'])
    return 'a nlchar 3D cartoon character, ' + ', '.join(details) + ', ' + row['background']


def draw_groups(rows):
    counts = Counter((row['view'], row['framing']) for row in rows)
    groups = []
    for repetition, (sample_seed, train_seed) in enumerate(((731, 101), (2027, 202), (6173, 303)), 1):
        order = list(rows)
        random.Random(sample_seed).shuffle(order)
        chosen, selected_counts = [], Counter()
        for matches in (
            lambda row: row['view'] == 'side',
            lambda row: row['view'] == 'front' and row['framing'] == 'full body'
                        and row['pose'].startswith('standing'),
            lambda row: row['pose'].startswith('sitting'),
        ):
            index = next(i for i, row in enumerate(order) if matches(row))
            row = order.pop(index)
            chosen.append(row)
            selected_counts[row['view'], row['framing']] += 1
        while order:
            weights = {key: (len(chosen) + 1) * count / len(rows) - selected_counts[key]
                       for key, count in counts.items()}
            index = max(range(len(order)), key=lambda i: weights[order[i]['view'], order[i]['framing']])
            row = order.pop(index)
            chosen.append(row)
            selected_counts[row['view'], row['framing']] += 1

        for size in (10, 30, 60):
            images = chosen[:size]
            groups.append(dict(run_id=f'r{repetition}-n{size:02}', repetition=repetition,
                               dataset_size=size, sample_seed=sample_seed, train_seed=train_seed,
                               image_ids=[row['id'] for row in images]))
            csv_file(ROOT / 'splits' / f'r{repetition}-n{size:02}.csv',
                     [dict(id=row['id'], file=row['processed'], caption=row['caption']) for row in images])
    return groups


def visual_hash(image):
    luminance = np.asarray(image.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    coefficients = dctn(luminance, norm='ortho')[:8, :8].flatten()[1:]
    return coefficients > np.median(coefficients)


def evaluate_plan(groups):
    prompts = json.loads((ROOT / 'prompts.json').read_text(encoding='utf8'))
    sample = random.Random(52411)
    seeds = {'basic': sample.sample(range(2**32), 20), 'novel': sample.sample(range(2**32), 5)}
    jobs = dict(pilot=dict(image_ids=groups[1]['image_ids'], train_seed=988),
                base='stable-diffusion-v1-5/stable-diffusion-v1-5', approach='UNet LoRA',
                resolution=512, rank=8, learning_rate=1e-4, lr_scheduler='constant',
                effective_batch_size=1, max_train_steps=600, checkpoints=[200, 400, 600],
                train_preprocessing='deterministic padded RGB original', training_augmentation=False,
                sampler='DDIM', inference_steps=30, cfg=7.5, lora_scale=1, negative_prompt='',
                generation_seeds=seeds, prompts=prompts, training_runs=groups,
                status='pilot starting values. Confirm evaluation counts and final settings after pilot.')
    (ROOT / 'experiment.json').write_text(json.dumps(jobs, indent=2), encoding='utf8')
    planned = []
    for run in [{'run_id': 'baseline', 'dataset_size': 0}, *groups]:
        for prompt in prompts:
            for seed in seeds[prompt['test']]:
                planned.append(dict(run_id=run['run_id'], dataset_size=run['dataset_size'],
                                    prompt_id=prompt['id'], test=prompt['test'], generation_seed=seed))
    random.Random(49211).shuffle(planned)
    for index, row in enumerate(planned, 1):
        row['image_id'] = f'G{index:04}'
    csv_file(ROOT / 'evaluation' / 'provisional_key.csv', planned)
    requirements = {row['id']: row['checks'] for row in prompts}
    slots = max(map(len, requirements.values()))
    for rater in range(1, 4):
        order = list(planned)
        random.Random(74821 + rater).shuffle(order)
        rating = []
        for row in order:
            scores = dict(image_id=row['image_id'], rater_id=rater, prompt_id=row['prompt_id'],
                          fidelity='', quality='', failure_flag='')
            checks = requirements[row['prompt_id']]
            for i in range(slots):
                scores[f'check_{i+1}'] = checks[i] if i < len(checks) else ''
                scores[f'check_{i+1}_score'] = ''
            scores['notes'] = ''
            rating.append(scores)
        csv_file(ROOT / 'evaluation' / f'rater_{rater}_round1.csv', rating)
        random.Random(75671 + rater).shuffle(order)
        csv_file(ROOT / 'evaluation' / f'rater_{rater}_round2.csv',
                 [dict(image_id=row['image_id'], rater_id=rater, naiwa_similarity='', notes='') for row in order])


def sheets(rows, augmentations):
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 21)
    for category, subset in [('train', rows[:60]), ('references', rows[60:])]:
        cols = 8 if category == 'train' else 6
        tile = 148
        board = Image.new('RGB', (cols*tile, math.ceil(len(subset)/cols)*(tile+33)), '#ffffff')
        draw = ImageDraw.Draw(board)
        for index, row in enumerate(subset):
            x, y = (index % cols)*tile, (index//cols)*(tile+33)
            with Image.open(ROOT / row['processed']) as image:
                board.paste(image.resize((tile-8, tile-8), Image.Resampling.LANCZOS), (x+4, y+4))
            draw.text((x+10, y+tile), row['id'], font=font, fill='#273445')
        board.save(ROOT / f'{category}-preview.jpg', quality=92)

    labels = ['Original', 'Exposure +4%', 'Framing -7%']
    examples = [rows[1], rows[17], rows[55], rows[59]]
    paths = {(row['id'], row['variant']): row['file'] for row in augmentations}
    tile = 190
    board = Image.new('RGB', (3*tile+95, len(examples)*tile+43), '#ffffff')
    draw = ImageDraw.Draw(board)
    for col, label in enumerate(labels):
        draw.text((90 + col*tile, 7), label, font=font, fill='#273445')
    for i, row in enumerate(examples):
        y = 40 + i*tile
        draw.text((11, y+75), row['id'], font=font, fill='#273445')
        for col, path in enumerate([row['processed'], *(paths[(row['id'], name)] for name in PRESETS)]):
            with Image.open(ROOT / path) as image:
                board.paste(image.resize((tile-8, tile-8), Image.Resampling.LANCZOS), (90+col*tile, y))
    board.save(ROOT / 'augmentation-preview.jpg', quality=93)


def main():
    for dirname in ('train', 'reference_nailong', 'reference_naiwa', 'augmentation', 'splits', 'evaluation'):
        (ROOT / dirname).mkdir(exist_ok=True)
    with (ROOT / 'sources.csv').open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    training = [row for row in rows if row['split'] == 'train']
    assert len(training) == 60 and 10 <= sum(row['split'] == 'reference_nailong' for row in rows) <= 15
    assert 5 <= sum(row['split'] == 'reference_naiwa' for row in rows) <= 10
    assert not ({row['source_group'] for row in training}
                & {row['source_group'] for row in rows if row['split'] != 'train'})
    augmentations, hashes = [], []
    for row in rows:
        stem = row['id']
        out = f"{row['split']}/{stem}.png"
        raw = ROOT / row['original']
        row['sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
        row['caption'] = caption(row) if row['split'] == 'train' else ''
        row['processed'] = out
        with Image.open(raw) as image:
            image.seek(int(row['frame']))
            row['original_width'], row['original_height'] = image.size
            frame = render(image)
            frame.save(ROOT / out)
            if row['split'] == 'train':
                hashes.append((stem, visual_hash(frame)))
                (ROOT / f'train/{stem}.txt').write_text(row['caption'] + '\n', encoding='utf8')
                for variant, params in PRESETS.items():
                    target = f'augmentation/{stem}-{variant}.png'
                    render(image, **params).save(ROOT / target)
                    augmentations.append(dict(id=stem, variant=variant, file=target, **params))
    assert len({row['sha256'] for row in rows}) == len(rows)
    groups = draw_groups(training)
    evaluate_plan(groups)
    csv_file(ROOT / 'manifest.csv', rows)
    csv_file(ROOT / 'augmentation' / 'manifest.csv', augmentations)
    nearest = sorted((int(np.sum(left != right)), a, b) for (a, left), (b, right) in combinations(hashes, 2))
    csv_file(ROOT / 'near-duplicate-review.csv',
             [dict(distance=dist, image_a=a, image_b=b) for dist, a, b in nearest[:30]])
    sheets(rows, augmentations)
    print('Counts', dict(Counter(row['split'] for row in rows)))
    print('Training coverage', Counter((row['view'], row['framing']) for row in training))
    print('Closest perceptual hashes', nearest[:8])


if __name__ == '__main__':
    main()
