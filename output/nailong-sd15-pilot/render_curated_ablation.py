"""Render the six curated-data ablation groups at matched seeds."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LABELS = {
    'control': '基线',
    'unet-5e-5': 'U-Net LR 5e-5',
    'unet-2e-4': 'U-Net LR 2e-4',
    'text-5e-6': '文本 LR 5e-6',
    'unet-rank16': 'U-Net rank 16',
    'text-3e-5': '文本 LR 3e-5',
}
BACKGROUND = '#edf3f4'
INK = '#14313c'
MUTED = '#49636d'
TEAL = '#007265'
TILE = 174
STEP = 181


def load_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def render(experiment, font_directory):
    comparison = experiment / 'comparison'
    plan = load_json(experiment / 'plan.json')
    summary = load_json(comparison / 'summary.json')
    with (comparison / 'scores.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = {(row['column'], int(row['seed'])): row for row in csv.DictReader(file)}
    columns = list(LABELS)
    assert set(summary) == set(columns)
    assert len(rows) == len(columns) * (len(plan['development_seeds']) + len(plan['fresh_seeds']))

    def font(size, bold=False):
        name = 'msyhbd.ttc' if bold else 'msyh.ttc'
        return ImageFont.truetype(str(font_directory / name), size)

    fonts = {size: font(size) for size in (16, 17, 19, 23)}
    bold = {size: font(size, True) for size in (19, 27, 45)}
    width, height = 2536, 1818
    board = Image.new('RGB', (width, height), BACKGROUND)
    draw = ImageDraw.Draw(board)
    draw.text((32, 19), '主体优先训练集  ·  奶龙 LoRA 超参数消融',
              font=bold[45], fill=INK)
    draw.text((35, 86), '同一组 30 张训练图  ·  每组 1200 步  ·  推理只输入「奶龙」',
              font=fonts[23], fill=MUTED)
    draw.text((35, 121), '均分', font=bold[19], fill=INK)
    for index, column in enumerate(columns):
        overall = summary[column]['all']
        score = overall['mean_similarity']
        value = f'{score:.3f}' if score is not None else '—'
        label = LABELS[column]
        draw.text((110 + 340 * index, 121), f'{label}  {value}', font=fonts[19], fill=TEAL)

    panels = [('development', '第一组固定种子', 32), ('fresh', '第二组固定种子', 1280)]
    for cohort, title, left in panels:
        seeds = plan[f'{cohort}_seeds']
        assert len(seeds) == 8
        draw.rounded_rectangle((left, 162, left + 1224, 1758), radius=13,
                               fill='white', outline='#d6e3e5')
        draw.text((left + 16, 173), title, font=bold[27], fill=INK)
        draw.line((left + 16, 214, left + 1208, 214), fill='#d6e3e5')
        draw.text((left + 16, 240), '随机种子', font=fonts[16], fill=MUTED)
        for index, column in enumerate(columns):
            x = left + 131 + index * STEP
            center = x + TILE / 2
            stats = summary[column][cohort]
            score = stats['mean_similarity']
            value = f'{score:.3f}' if score is not None else '—'
            count = stats['valid_images']
            draw.text((center, 240), LABELS[column], font=bold[19], fill=INK, anchor='mm')
            draw.text((center, 268), f'{value}  ·  有效 {count}/8', font=fonts[17], fill=TEAL, anchor='mm')
            for row_index, seed in enumerate(seeds):
                y = 297 + row_index * STEP
                if index == 0:
                    draw.text((left + 16, y + TILE / 2), str(seed),
                              font=fonts[16], fill=MUTED, anchor='lm')
                row = rows[column, seed]
                if row['dinov2_mean_cosine']:
                    with Image.open(comparison / row['file']) as sample:
                        board.paste(sample.convert('RGB').resize((TILE, TILE), Image.Resampling.LANCZOS), (x, y))
                else:
                    draw.rectangle((x, y, x + TILE - 1, y + TILE - 1), fill=BACKGROUND)
                    draw.text((center, y + TILE / 2), '无有效输出',
                              font=fonts[17], fill=MUTED, anchor='mm')

    draw.text((35, 1782), '列头为 DINOv2 相似度，对照 12 张留出的奶龙参考图。每个面板内，同一行使用同一个种子。',
              font=fonts[19], fill=MUTED, anchor='lm')
    board.save(experiment / '主体优先数据集_奶龙LoRA消融对比.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--font-directory', type=Path, default=Path('C:/Windows/Fonts'))
    args = parser.parse_args()
    render(args.experiment, args.font_directory)
