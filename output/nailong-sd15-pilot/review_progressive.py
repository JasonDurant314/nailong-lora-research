"""Verify final progressive-caption generations and render paired boards."""

import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from safetensors import safe_open

import review_curriculum

ROOT = Path(__file__).resolve().parent / "progressive"
RESULTS = ROOT / "results"


def main():
    plan = json.loads((ROOT / "plan.json").read_text(encoding="utf-8"))
    with (RESULTS / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = ["baseline25", "old-staged", "old-shuffled", "progressive", "shuffled"]
    cases = [("ID", seed) for seed in plan["identity_seeds"]] + [
        (prompt, seed) for prompt in ("BALL", "HAT", "BOOK", "SNOW") for seed in plan["identity_seeds"][:2]
    ]
    index = {(row["group"], row["prompt_id"], int(row["seed"])): row["file"] for row in rows}
    assert len(rows) == len(index) == 120
    assert set(index) == {(label, prompt, seed) for label in columns for prompt, seed in cases}
    assert Counter(row["group"] for row in rows) == {label: 24 for label in columns}
    assert len(list((RESULTS / "images").glob("*.png"))) == 120
    for name in index.values():
        with Image.open(RESULTS / "images" / name) as image:
            assert image.size == (512, 512)
            image.verify()
    for mode in ("progressive", "shuffled"):
        folder = RESULTS / mode / "lora"
        assert set(json.loads((folder / "exposures.json").read_text()).values()) == {40}
        counts = json.loads((folder / "caption_counts.json").read_text())
        assert len(counts) == 30
        assert all(row == {"detailed": 10, "short": 11, "name_only": 19} for row in counts.values())
        for adapter in [folder, *(folder / f"checkpoint-{step}" for step in plan["checkpoints"])]:
            with safe_open(adapter / "pytorch_lora_weights.safetensors", framework="numpy") as weights:
                keys = list(weights.keys())
                assert any(key.startswith("unet.") for key in keys)
                assert any(key.startswith("text_encoder.") for key in keys)
    review_curriculum.RESULTS = RESULTS
    for offset in range(0, len(cases), 8):
        review_curriculum.board(ROOT / f"all-finals-{offset // 8 + 1}.jpg", columns, cases[offset:offset + 8], index, 190)
    selected = cases[:4] + [(prompt, plan["identity_seeds"][0]) for prompt in ("BALL", "HAT", "BOOK", "SNOW")]
    review_curriculum.board(ROOT / "final-comparison.jpg",
                            ["baseline25", "progressive", "shuffled"], selected, index, 225)
    print("Verified 120 final images, full adapters, checkpoints and identical caption totals per image.")


if __name__ == "__main__":
    main()
