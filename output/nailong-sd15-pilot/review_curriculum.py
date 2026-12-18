"""Verify paired curriculum outputs and render fixed-seed comparisons."""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent / "curriculum"
RESULTS = ROOT / "results"
WEIGHTS = "pytorch_lora_weights.safetensors"


def board(path, columns, cases, index, tile):
    left = 125
    top = 42
    canvas = Image.new("RGB", (left + tile * len(columns), top + tile * len(cases)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for col, label in enumerate(columns):
        draw.text((left + col * tile + 5, 12), label, fill="#1d2836", font=font)
    for row, (prompt, seed) in enumerate(cases):
        y = top + tile * row
        draw.text((8, y + tile // 3), prompt, fill="#1d2836", font=font)
        draw.text((8, y + tile // 3 + 25), str(seed), fill="#1d2836", font=font)
        for col, label in enumerate(columns):
            with Image.open(RESULTS / "images" / index[label, prompt, seed]) as image:
                canvas.paste(image.resize((tile - 8, tile - 8), Image.Resampling.LANCZOS),
                             (left + col * tile + 4, y + 4))
    canvas.save(path, quality=93)


def main():
    plan = json.loads((ROOT / "plan.json").read_text(encoding="utf-8"))
    with (RESULTS / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = ["baseline25"] + [
        f"{mode}-{step}" for mode in ("staged", "shuffled") for step in (300, 600, 1200)
    ]
    expected_cases = [("ID", seed) for seed in plan["identity_seeds"]] + [
        (prompt, seed) for prompt in ("BALL", "HAT", "BOOK", "SNOW") for seed in plan["identity_seeds"][:2]
    ]
    expected = {(label, prompt, seed) for label in columns for prompt, seed in expected_cases}
    index = {(row["group"], row["prompt_id"], int(row["seed"])): row["file"] for row in rows}
    assert len(rows) == len(index) == 168 and set(index) == expected
    assert len(list((RESULTS / "images").glob("*.png"))) == 168
    for name in index.values():
        with Image.open(RESULTS / "images" / name) as image:
            assert image.size == (512, 512)
            image.verify()
    for mode in ("staged", "shuffled"):
        exposures = json.loads((RESULTS / mode / "lora/exposures.json").read_text())
        assert len(exposures) == 30 and set(exposures.values()) == {40}
        for step in (300, 600, 1200):
            with safe_open(RESULTS / mode / f"lora/checkpoint-{step}" / WEIGHTS, framework="numpy") as weights:
                keys = list(weights.keys())
                assert any(k.startswith("text_encoder.") for k in keys)
                assert any(k.startswith("unet.") for k in keys)
    for offset in range(0, len(expected_cases), 8):
        board(ROOT / f"all-stages-{offset // 8 + 1}.jpg", columns, expected_cases[offset:offset + 8], index, 160)
    selected = expected_cases[:4] + [(prompt, plan["identity_seeds"][0]) for prompt in ("BALL", "HAT", "BOOK", "SNOW")]
    board(ROOT / "final-comparison.jpg", ["baseline25", "staged-1200", "shuffled-1200"], selected, index, 225)
    print("Verified all 168 paired images, six checkpoint adapters and equal image exposures.")


if __name__ == "__main__":
    main()
