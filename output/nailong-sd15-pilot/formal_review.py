"""Verify formal outputs and prepare comparison sheets and blinded rating files."""

import argparse
import csv
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open

from formal import ROOT, WEIGHTS, read_json


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_results(plan, results):
    run_ids = ["base", *(run["run_id"] for run in plan["runs"])]
    expected = {
        (run_id, case["id"], case["seed"]): f"{run_id}_{case['id']}_{case['seed']}.png"
        for run_id in run_ids for case in plan["cases"]
    }
    with (results / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    index = {(row["run_id"], row["prompt_id"], int(row["seed"])): row["file"] for row in rows}
    assert len(rows) == len(expected) and index == expected
    assert {path.name for path in (results / "images").glob("*.png")} == set(expected.values())
    for filename in expected.values():
        with Image.open(results / "images" / filename) as image:
            assert image.size == (plan["resolution"],) * 2
            image.verify()
    for run_id in run_ids[1:]:
        assert read_json(results / run_id / "training_time.json")["wall_seconds"] > 0
        adapter = results / run_id / "lora"
        checkpoints = [adapter / f"checkpoint-{step}" for step in plan["checkpoints"]]
        for folder in [adapter, *checkpoints]:
            with safe_open(folder / WEIGHTS, framework="numpy") as weights:
                keys = weights.keys()
                assert any(key.startswith("unet.") for key in keys)
                assert any(key.startswith("text_encoder.") for key in keys)
    return rows, index


def comparison_sheets(plan, results, index, destination):
    chosen = {}
    for case in plan["cases"]:
        chosen.setdefault(case["id"], case)
    tile = 202
    left = 142
    top = 41
    font = ImageFont.load_default(size=16)
    for repetition in (1, 2, 3):
        columns = ["base", *(run["run_id"] for run in plan["runs"] if run["repetition"] == repetition)]
        board = Image.new("RGB", (left + tile * len(columns), top + tile * len(chosen)), "#f4f4f2")
        draw = ImageDraw.Draw(board)
        for col, (label, run_id) in enumerate(zip(("Base", "10 images", "30 images", "60 images"), columns)):
            draw.text((left + col * tile + 6, 11), f"{label}  [{run_id}]", fill="#1c262b", font=font)
        for row, case in enumerate(chosen.values()):
            y = top + row * tile
            draw.text((10, y + 62), case["id"], fill="#1c262b", font=font)
            draw.text((10, y + 87), f"Seed {case['seed']}", fill="#1c262b", font=font)
            for col, run_id in enumerate(columns):
                filename = index[run_id, case["id"], case["seed"]]
                with Image.open(results / "images" / filename) as image:
                    board.paste(image.resize((tile - 8, tile - 8), Image.Resampling.LANCZOS),
                                (left + col * tile + 4, y + 4))
        board.save(destination / f"comparison-r{repetition}.jpg", quality=92)


def blind_packets(plan, results, rows, destination):
    blind = destination / "blind"
    image_dir = blind / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    random.Random(202612044711).shuffle(rows)
    cases = {(case["id"], case["seed"]): case for case in plan["cases"]}
    sizes = {"base": 0, **{run["run_id"]: run["dataset_size"] for run in plan["runs"]}}
    mapping = []
    for index, row in enumerate(rows, 1):
        image_id = f"G{index:04d}"
        shutil.copyfile(results / "images" / row["file"], image_dir / f"{image_id}.png")
        case = cases[row["prompt_id"], int(row["seed"])]
        mapping.append({"image_id": image_id, **row, "dataset_size": sizes[row["run_id"]],
                        "test": case["test"], "prompt_text": case["text"]})
    write_csv(destination / "blind-key.csv", mapping)
    for rater in (1, 2, 3):
        order_one = random.Random(202612044721 + rater).sample(mapping, len(mapping))
        order_two = random.Random(202612044731 + rater).sample(mapping, len(mapping))
        round_one = []
        for row in order_one:
            case = cases[row["prompt_id"], int(row["seed"])]
            entry = dict(image_id=row["image_id"], rater_id=rater, prompt_id=case["id"],
                         prompt=case["text"], fidelity="", quality="", failure_flag="", failure_reason="")
            for slot in range(4):
                number = slot + 1
                entry[f"check_{number}"] = case["checks"][slot] if slot < len(case["checks"]) else ""
                entry[f"check_{number}_score"] = ""
            entry["notes"] = ""
            round_one.append(entry)
        write_csv(blind / f"rater_{rater}_round1.csv", round_one)
        write_csv(blind / f"rater_{rater}_round2.csv", [
            dict(image_id=row["image_id"], rater_id=rater, naiwa_similarity="", notes="")
            for row in order_two
        ])

    dataset = ROOT.parent / "nailong-dataset"
    refs = blind / "reference"
    with (dataset / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"].startswith("reference_"):
                target = refs / row["split"] / Path(row["processed"]).name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dataset / row["processed"], target)
    (blind / "评分说明.txt").write_text(
        "请使用分配给你的两份表，按表内顺序在 images 文件夹查找匿名图片。\n"
        "正式评分前，三位评分者用另选的练习图对齐分数尺度。正式评分各自独立完成。\n\n"
        "第一轮参照 reference/reference_nailong。\n"
        "奶龙还原度 1–5 分。1 分无法辨认，3 分可辨认但主要比例或特征明显偏离，"
        "5 分主要特征与比例接近参考。\n"
        "视觉质量 1–5 分。1 分严重结构或成像问题，3 分主体完整但有明显缺陷，"
        "5 分画面清楚、结构协调、没有明显伪影。\n"
        "每项提示词要求完成记 1，无法确认或未完成记 0。表中空白的要求项留空。\n"
        "生成失败填 1 并写原因，成功填 0。主体无法辨认时，还原度记 1，"
        "各项已列出的提示词要求记 0。\n\n"
        "第二轮参照 reference/reference_naiwa。\n"
        "奶蛙相似度 1–5 分。1 分基本无参考特征，3 分有部分相似特征，5 分整体接近参考。"
        "先对照参考图确认可观察的眼形、头脸轮廓、躯干形状和四肢比例。"
        "主体无法判别时留空，备注写无法评价。\n",
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    destination = ROOT / "formal"
    plan = read_json(destination / "plan.json")
    rows, index = verify_results(plan, args.results)
    comparison_sheets(plan, args.results, index, destination)
    blind_packets(plan, args.results, rows, destination)
    print(f"Verified {len(rows)} originals and prepared three blinded rating packets.")
