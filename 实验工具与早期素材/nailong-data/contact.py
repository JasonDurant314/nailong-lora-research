import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
ROWS = json.loads((ROOT / 'candidates.json').read_text(encoding='utf8'))
FONT = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 15)


def sheet(rows, name):
    cols = 8
    width, height = 126, 143
    board = Image.new('RGB', (cols * width, ((len(rows) + cols - 1) // cols) * height), '#f3f5f8')
    draw = ImageDraw.Draw(board)
    for i, row in enumerate(rows):
        x, y = (i % cols) * width, (i // cols) * height
        with Image.open(ROOT / 'candidates' / row['file']) as opened:
            im = opened.convert('RGBA')
            im = im.crop(im.getbbox())
            im.thumbnail((116, 115), Image.Resampling.LANCZOS)
        draw.rectangle((x + 2, y + 2, x + width - 3, y + 118), fill='white')
        board.paste(im, (x + (width-im.width)//2, y + (120-im.height)//2), im)
        draw.text((x + 6, y + 119), f"{row['index']:03}  {row['width']}px", font=FONT, fill='#17263a')
    board.save(ROOT / name, quality=89)


for index, row in enumerate(ROWS, 1):
    row['index'] = index
dragons = [row for row in ROWS if row['group'] != 'naiwa']
for offset in range(0, len(dragons), 64):
    sheet(dragons[offset:offset+64], f'contact-{offset//64+1}.jpg')
sheet([row for row in ROWS if row['group'] == 'naiwa'], 'contact-naiwa.jpg')
