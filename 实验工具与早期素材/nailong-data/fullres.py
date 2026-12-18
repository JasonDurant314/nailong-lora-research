import concurrent.futures
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect import download

ROOT = Path(__file__).parent
NUMBERS = [
    19,20,22,23,25,27,29,30,31,32,33,35,36,37,38,39,41,42,43,44,45,48,
    49,51,52,54,55,56,57,59,60,61,62,63,64,
    66,67,68,71,72,73,75,78,80,84,86,87,88,90,91,92,93,94,95,
    96,97,98,99,101,103,106,107,108,109,110,114,116,
    121,122,124,125,127,128,129,131,133,134,135,
    152,154,155,156,158,159,160,161,162,164,165,166,167,171,172,
    189,192,193,194,197,198,201,203,204,
    253,254,255,256,257,259,260,262,263,264,265,266,267,
    270,272,273,274,275,276,280,281,283,
]


def reference(im):
    rgb = Image.new('RGBA', im.size, 'white')
    rgb.alpha_composite(im.convert('RGBA'))
    return np.asarray(rgb.convert('RGB').resize((40,40), Image.Resampling.LANCZOS), dtype=np.float32)


def get(row):
    base, stem = row['asset'].rsplit('/', 1)
    url = f"{base}/c{Path(stem).stem}.webp"
    out = ROOT / 'fullres' / f"{row['index']:03}.webp"
    try:
        if not out.exists():
            data = download(url)
            with Image.open(io.BytesIO(data)) as image:
                if min(image.size) < 500:
                    raise ValueError(f'Unexpected dimensions {image.size}')
                image.verify()
            out.write_bytes(data)
        with Image.open(ROOT / 'candidates' / row['file']) as preview:
            target = reference(preview)
        with Image.open(out) as animated:
            differences = []
            for frame in range(animated.n_frames):
                animated.seek(frame)
                differences.append(np.mean((reference(animated) - target)**2))
            frame = int(np.argmin(differences))
            animated.seek(frame)
            im = animated.convert('RGBA')
            im = im.crop(im.getbbox())
            im.thumbnail((116,115), Image.Resampling.LANCZOS)
        row['asset'], row['file'], row['frame'] = url, out.name, frame
        return row, im
    except Exception as error:
        print(row['index'], str(error)[:140], flush=True)
        return None


def main():
    (ROOT / 'fullres').mkdir(exist_ok=True)
    rows = json.loads((ROOT / 'candidates.json').read_text(encoding='utf8'))
    picked = [dict(rows[n-1], index=n) for n in NUMBERS]
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        results = [r for r in pool.map(get, picked) if r]
    (ROOT / 'fullres.json').write_text(json.dumps([item[0] for item in results], ensure_ascii=False, indent=2), encoding='utf8')
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 17)
    for offset in range(0, len(results), 64):
        group = results[offset:offset+64]
        board = Image.new('RGB',(1008, ((len(group)+7)//8)*143), '#f3f5f8')
        draw = ImageDraw.Draw(board)
        for i, (row, im) in enumerate(group):
            x,y = (i%8)*126, (i//8)*143
            draw.rectangle((x+2,y+2,x+123,y+118), fill='white')
            board.paste(im, (x+(126-im.width)//2,y+(120-im.height)//2), im)
            draw.text((x+6,y+120), f"{row['index']:03}  f{row['frame']}", font=font, fill='#17263a')
        board.save(ROOT / f'fullres-{offset//64+1}.jpg', quality=90)
    print('Full size', len(results), flush=True)


if __name__ == '__main__':
    main()
