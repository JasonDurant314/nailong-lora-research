import concurrent.futures
import io
import json
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from PIL import Image

ROOT = Path(__file__).parent
OFFICIAL = 'https://linktr.ee/nailoong'
NAIWA = 'https://naiwahub.com/zh/memes'
EXTRA = ['800111n5t9xAw', '798416w61Wsxr', '7980911u7YXNR', '772928VZBzIQv',
         '77292779RPziF', '770181HJhkAfo', '770142Sid6LEJ']


def download(url):
    response = requests.get(url, timeout=14)
    response.raise_for_status()
    return response.content


def pack(url):
    doc = BeautifulSoup(download(url), 'html.parser')
    title = doc.h1.get_text(strip=True)
    group = url.split('/')[4]
    rows = []
    for index, img in enumerate(doc.select('img.sticker[src]'), 1):
        rows.append(dict(key=f'{group}-{index:02}', group=group, title=title,
                         page=url, asset=urljoin(url, img['src'])))
    print(title, len(rows), flush=True)
    return rows


def naiwas():
    doc = BeautifulSoup(download(NAIWA), 'html.parser')
    rows = {}
    for img in doc.select('img[src^="/media/"]')[:150]:
        url = urljoin(NAIWA, img['src'])
        anchor = img.find_parent('a', href=True)
        title = img.get('alt', '')
        if '奶蛙' not in title:
            continue
        rows[url] = dict(key=f'frog-{len(rows)+1:02}', group='naiwa', title=title,
                         page=urljoin(NAIWA, anchor['href']) if anchor else NAIWA, asset=url)
    return list(rows.values())


def save(row):
    try:
        data = download(row['asset'])
        with Image.open(io.BytesIO(data)) as image:
            row['width'], row['height'] = image.size
            row['frames'] = getattr(image, 'n_frames', 1)
            image.verify()
        suffix = Path(row['asset']).suffix
        row['file'] = row['key'] + suffix
        (ROOT / 'candidates' / row['file']).write_bytes(data)
        return row
    except Exception as error:
        print(row['key'], str(error)[:160], flush=True)
        return None


def run():
    (ROOT / 'candidates').mkdir(exist_ok=True)
    homepage = BeautifulSoup(download(OFFICIAL), 'html.parser')
    urls = [a['href'] for a in homepage.select('a[href*="whatsticker.online/p/"]')
            if not any(x in a['href'] for x in (
                '788117', '768776', '763153', '740685', '748668', '759645', '761736'))]
    urls.extend(f'https://whatsticker.online/p/{key}' for key in EXTRA)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        packs = list(pool.map(pack, urls))
        items = [row for group in packs for row in group] + naiwas()
        saved = [row for row in pool.map(save, items) if row]
    (ROOT / 'candidates.json').write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding='utf8')
    print('Saved', len(saved), flush=True)


if __name__ == '__main__':
    run()
