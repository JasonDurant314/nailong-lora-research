"""Score paired name-only samples against held-out Nailong images."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


def embeddings(images, processor, model):
    chunks = []
    with torch.inference_mode():
        for offset in range(0, len(images), 8):
            inputs = processor(images=images[offset:offset+8], return_tensors='pt')
            outputs = model(**inputs).last_hidden_state[:, 0]
            chunks.append(F.normalize(outputs, dim=-1))
    return torch.cat(chunks)


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert('RGB')


def average(values):
    return round(mean(values), 6) if values else None


def summarize(rows, cohorts):
    columns = list(dict.fromkeys(row['column'] for row in rows))
    summary = {column: {} for column in columns}
    for name, seeds in cohorts.items():
        cohort = {column: [row for row in rows if row['column'] == column and row['seed'] in seeds]
                  for column in columns}
        scores = {column: {row['seed']: float(row['dinov2_mean_cosine']) for row in samples
                           if row['dinov2_mean_cosine'] != ''}
                  for column, samples in cohort.items()}
        control = scores[columns[0]]
        for column, samples in cohort.items():
            visible = scores[column]
            paired = sorted(visible.keys() & control.keys())
            summary[column][name] = {
                'mean_similarity': average(list(visible.values())),
                'paired_mean_similarity': average([visible[seed] for seed in paired]),
                'paired_control_mean_similarity': average([control[seed] for seed in paired]),
                'paired_wins': sum(visible[seed] > control[seed] + 0.001 for seed in paired),
                'paired_images': len(paired),
                'valid_images': len(visible),
                'filtered': sum(row['filtered'] == '1' for row in samples),
                'blank': sum(row['filtered'] == '0' and row.get('blank') == '1' for row in samples),
                'images': len(samples),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--plan', type=Path, help='Report development and fresh seed cohorts separately.')
    args = parser.parse_args()
    torch.set_num_threads(4)
    with (args.comparison / 'manifest.csv').open(encoding='utf8', newline='') as file:
        rows = list(csv.DictReader(file))
    assert {row['text'] for row in rows} == {'奶龙'}
    cols = list(dict.fromkeys(row['column'] for row in rows))
    seeds = {row['seed'] for row in rows}
    assert len(rows) == len(cols)*len(seeds)
    assert len({(row['column'], row['seed']) for row in rows}) == len(rows)

    valid_rows = []
    images = []
    for row in rows:
        row['blank'] = ''
        row['dinov2_mean_cosine'] = ''
        if row['filtered'] == '1':
            continue
        image = open_rgb(args.comparison / row['file'])
        row['blank'] = str(int(image.getbbox() is None))
        if row['blank'] == '0':
            valid_rows.append(row)
            images.append(image)
    if images:
        reference_files = sorted(args.references.glob('*.png'))
        assert len(reference_files) == 12
        processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
        model = AutoModel.from_pretrained(args.model, local_files_only=True, use_safetensors=True).eval()
        refs = embeddings([open_rgb(path) for path in reference_files], processor, model)
        outputs = embeddings(images, processor, model)
        for row, score in zip(valid_rows, (outputs @ refs.T).mean(dim=1).tolist()):
            row['dinov2_mean_cosine'] = f'{score:.6f}'
    with (args.comparison / 'scores.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cohorts = {'all': seeds}
    if args.plan:
        plan = json.loads(args.plan.read_text(encoding='utf8'))
        cohorts.update({name: {str(seed) for seed in plan[f'{name}_seeds']}
                        for name in ('development', 'fresh')})
        assert cohorts['development'].isdisjoint(cohorts['fresh'])
        assert cohorts['development'] | cohorts['fresh'] == seeds
    summary = summarize(rows, cohorts)
    (args.comparison / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    for column, cohorts in summary.items():
        total = cohorts['all']
        print(f"{column}: mean {total['mean_similarity']}, "
              f"{total['paired_wins']}/{total['paired_images']} paired wins vs {cols[0]}, "
              f"{total['valid_images']}/{total['images']} valid")


if __name__ == '__main__':
    main()
