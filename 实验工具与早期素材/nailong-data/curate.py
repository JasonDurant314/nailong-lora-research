import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
OUTPUT = ROOT.parent.parent / 'output' / 'nailong-dataset'
DRAGON_REF = {
    67: ('high angle', 'full body', 'reclining', 'eyes closed', 'holding a bottle'),
    68: ('three-quarter', 'upper body', 'sitting with folded hands', 'attentive', 'at a desk'),
    72: ('three-quarter', 'full body', 'stooping', 'looking down', 'holding a cord'),
    73: ('side', 'upper body', 'leaning on a desk', 'eyes closed', 'beside papers'),
    75: ('three-quarter', 'full body', 'standing', 'eyes closed', 'wearing a backpack'),
    78: ('front', 'upper body', 'reading', 'smiling', 'holding an open blue book'),
    189: ('three-quarter', 'upper body', 'tilting head', 'one eye partly closed', 'none'),
    192: ('front', 'upper body', 'sitting', 'neutral expression', 'at a table with a drink'),
    193: ('front', 'upper body', 'sitting', 'tired expression', 'behind a laptop and stacks of paper'),
    194: ('three-quarter', 'full body', 'walking', 'neutral expression', 'carrying a patterned bag'),
    201: ('side', 'full body', 'sitting', 'smiling', 'in an office chair'),
    203: ('front', 'upper body', 'standing', 'surprised expression', 'none'),
}
NAIWA_REF = {
    334: ('three-quarter', 'full body', 'standing', 'side glance'),
    302: ('three-quarter', 'upper body', 'resting chin in hand', 'side glance'),
    305: ('three-quarter', 'full body', 'laughing with hands on belly', 'mouth wide open'),
    308: ('side', 'close-up', 'looking sideways', 'neutral expression'),
    310: ('front', 'upper body', 'holding both hands to head', 'open mouth'),
    327: ('front', 'full body', 'standing', 'neutral expression'),
    333: ('low angle', 'close-up', 'looking into camera', 'neutral expression'),
    359: ('three-quarter', 'full body', 'taking a wide stance', 'focused expression'),
    360: ('front', 'upper body', 'crossing arms', 'frowning'),
}
FRAME_OVERRIDE = {96: 11, 265: 12}


def main():
    full = {row['index']: row for row in json.loads((ROOT / 'fullres.json').read_text(encoding='utf8'))}
    candidates = json.loads((ROOT / 'candidates.json').read_text(encoding='utf8'))
    labels = [line.split('|') for line in (ROOT / 'train-labels.txt').read_text(encoding='utf8').splitlines() if line]
    rows = []
    parts = [('train', 'NL', [(int(key), rest) for key, *rest in labels]),
             ('reference_nailong', 'RN', list(DRAGON_REF.items())),
             ('reference_naiwa', 'RW', [(key, (*fields, 'none')) for key, fields in NAIWA_REF.items()])]
    for split, prefix, items in parts:
        for index, (key, fields) in enumerate(items, 1):
            view, framing, pose, expression, prop = fields
            id_ = f'{prefix}{index:03}'
            is_naiwa = split == 'reference_naiwa'
            entry = dict(candidates[key-1], frame=0) if is_naiwa else full[key]
            source = ROOT / ('candidates' if is_naiwa else 'fullres') / entry['file']
            target = Path('originals') / split / (id_ + source.suffix)
            (OUTPUT / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, OUTPUT / target)
            background = {
                283: 'against blue sky and green hills',
                194: 'against a white backdrop with blue motion lines',
                327: 'against a blue wall',
                333: 'against a muted gray backdrop',
            }.get(key, 'on a plain background')
            rows.append(dict(id=id_, split=split, original=target.as_posix(), source_group=entry['group'],
                             source_item=entry['key'], source_title=entry['title'], source_page=entry['page'],
                             source_asset=entry['asset'], frame=FRAME_OVERRIDE.get(key, entry['frame']), view=view, framing=framing,
                             pose=pose, expression=expression, prop=prop, background=background))
    with (OUTPUT / 'sources.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
