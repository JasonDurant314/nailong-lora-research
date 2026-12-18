"""Build four independently randomized rating packets for the retained adapter."""

import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

WORK = Path.cwd()
MODEL = WORK / "output/nailong-sd15-pilot"
OUT = WORK / "output/人工盲评_当前主配置"
TMP = Path(__file__).resolve().parent / "blind-materials"
FONT = "BlindChinese"
pdfmetrics.registerFont(TTFont(FONT, "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
W, H = A4


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


TASKS = {
    "ID": ("奶龙", []),
    "BALL": ("奶龙，手持红球，全身", ["手持球", "球为红色", "全身入画"]),
    "HAT": ("奶龙，戴蓝帽，全身", ["戴着帽子", "帽子为蓝色", "全身入画"]),
    "BOOK": ("奶龙，坐着阅读打开的书", ["坐姿", "持有打开的书", "看向书本"]),
    "SNOW": ("奶龙，站在雪地里，全身", ["站姿", "地面覆盖积雪", "全身入画"]),
}


def text(c, x, y, content, size=10, color="#223044"):
    c.setFillColor(HexColor(color))
    c.setFont(FONT, size)
    c.drawString(x, y, content)


def paragraph(c, y, content, size=10.5, width=W - 80):
    line = ""
    for char in content:
        if pdfmetrics.stringWidth(line + char, FONT, size) > width:
            text(c, 40, y, line, size)
            line = char
            y -= size * 1.75
        else:
            line += char
    if line:
        text(c, 40, y, line, size)
        y -= size * 1.75
    return y - 9


def new_page(c, title, rater, page):
    text(c, 34, H - 35, title, 15)
    text(c, 34, 22, f"评分者 {rater}    第 {page} 页", 9, "#586474")
    c.setStrokeColor(HexColor("#d4dbe2"))
    c.line(34, H - 48, W - 34, H - 48)


def instructions(c, rater, round_number):
    new_page(c, f"人工盲评 · 第{round_number}轮", rater, 1)
    if round_number == 1:
        lines = [
            "本轮共有 40 张正式图片。按本册顺序独立看图，在评分表“第一轮”填写黄色单元格。图片编号用于核对，编号和顺序均不表示表现好坏。",
            "先查看本册的奶龙参考图，再用练习页的 4 张图片共同校准评分尺度。练习图片与正式图片不同，练习分数写在临时纸上。随后各自独立评分。",
            "奶龙还原度用 1–5 分。1 分基本无法辨认奶龙，3 分可辨认但主要比例或特征明显偏离，5 分主要特征与比例接近固定参考。2、4 分介于相邻状态之间。",
            "视觉质量用 1–5 分。1 分严重结构或成像问题，3 分主体完整但有明显缺陷，5 分画面清楚、结构协调、无明显伪影。还原度和视觉质量分别评分。",
            "提示词要求逐项记 0 或 1。确认完成记 1，未完成或无法确认记 0。仅“奶龙”的图片没有额外动作要求，三个要求及得分栏均留空。",
            "生成失败填 0 或 1。无可辨认角色、严重损坏等记 1 并填写原因。无法辨认奶龙时还原度记 1，无法确认完成的要求记 0。能够评价的畸形图照常评分。",
            "多角色时，奶龙还原度评价画面中最大的目标角色。大小接近时选靠左的角色，并在备注写“多角色”。视觉质量评价整幅图片。仅姿态不对时在要求项记 0。",
            "完成第一轮后保存评分表，再打开第二轮材料。正式评分保留自己的原始分数，发现有分歧可写备注。可分两次各评 20 张，中途记录进度。",
        ]
    else:
        lines = [
            "完成第一轮并保存后，开始本轮。按本册重新打乱的顺序看同一批 40 张图片，在评分表“第二轮”填写奶蛙相似度。",
            "先查看本册的 9 张固定奶蛙参考图。根据参考图中的眼睛突出程度与位置、头脸延长轮廓、头身过渡、梨形躯干及四肢比例，判断是否出现相似的特征组合。",
            "奶蛙相似度用 1–5 分。1 分基本没有参考特征，3 分部分特征相似，5 分整体接近参考图。2、4 分介于相邻状态之间。",
            "适用性填 1 或 0。主体可评价时填 1 并打 1–5 分。主体无法判别时填 0、相似度留空、写明原因。可评价的畸形图仍打分。",
            "多角色时仍评价画面中最大的目标角色。大小接近时选靠左的角色。请依据固定参考特征评分，并把严重畸形、多角色等现象写入备注。",
            "保存并返回同一份 Excel 评分表。第一轮和第二轮均保留原始记录。材料中图片编号与评分表一致，可用编号核对。",
        ]
    y = H - 82
    for line in lines:
        y = paragraph(c, y, line)
    assert y > 60, y
    c.showPage()


def tile_page(c, items, title, rater, page, reference=False):
    new_page(c, title, rater, page)
    cell_w = (W - 82) / 2
    cell_h = (H - 104) / 2
    for slot, item in enumerate(items):
        col, row = slot % 2, slot // 2
        x = 34 + col * (cell_w + 14)
        top = H - 65 - row * cell_h
        label = item["label"]
        text(c, x, top - 8, label, 11)
        image_size = cell_w - 2
        image_y = top - 27 - image_size
        c.drawImage(ImageReader(str(item["path"])), x, image_y,
                    width=image_size, height=image_size, preserveAspectRatio=True, anchor="c")
        if not reference and "prompt" in item:
            text(c, x, image_y - 19, item["prompt"], 9)
            text(c, x, image_y - 37, item["requirements"], 8.5, "#586474")
    c.showPage()


def build_book(path, rater, round_number, ordered, references, practice):
    c = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
    c.setTitle(f"人工盲评 评分者{rater} 第{round_number}轮")
    c.setAuthor("研究小组")
    instructions(c, rater, round_number)
    page = 2
    for start in range(0, len(references), 4):
        tile_page(c, references[start:start + 4], "固定参考图", rater, page, reference=True)
        page += 1
    if round_number == 1:
        tile_page(c, practice, "评分校准练习", rater, page)
        page += 1
    lookup = {}
    for start in range(0, len(ordered), 4):
        tiles = []
        for position, record in enumerate(ordered[start:start + 4], start + 1):
            lookup[record["image_id"]] = page
            task, checks = TASKS[record["prompt_id"]]
            tiles.append(dict(path=record["path"], label=f"{position:02d}   {record['image_id']}",
                              prompt=task if round_number == 1 else "",
                              requirements="要求  " + "、".join(checks) if checks and round_number == 1 else ""))
        tile_page(c, tiles, "正式图片", rater, page)
        page += 1
    c.save()
    return lookup, page - 1


def main():
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    private = OUT / "组织者保留"
    private.mkdir(exist_ok=True)
    records = []
    for row in read_csv(MODEL / "curated-followup/comparison/manifest.csv"):
        if row["column"] == "caption-25":
            records.append(dict(prompt_id="ID", seed=int(row["seed"]), prompt="奶龙",
                                source=str(MODEL / "curated-followup/comparison" / row["file"])))
    for row in read_csv(MODEL / "progressive/results/manifest.csv"):
        if row["group"] == "baseline25" and row["prompt_id"] != "ID":
            records.append(dict(prompt_id=row["prompt_id"], seed=int(row["seed"]), prompt=row["text"],
                                source=str(MODEL / "progressive/results/images" / row["file"])))
    assert len(records) == len({(r["prompt_id"], r["seed"]) for r in records}) == 40
    assert sum(r["prompt_id"] == "ID" for r in records) == 32
    random.Random(202612050701).shuffle(records)
    cache = TMP / "images"
    cache.mkdir(exist_ok=True)
    for index, record in enumerate(records, 1):
        image_id = f"H{index:03d}"
        record["image_id"] = image_id
        record["sha256"] = hashlib.sha256(Path(record["source"]).read_bytes()).hexdigest()
        image = Image.open(record["source"]).convert("RGB")
        assert image.size == (512, 512)
        image.save(cache / f"{image_id}.jpg", quality=96, subsampling=0)
        record["path"] = str(cache / f"{image_id}.jpg")
    write_csv(private / "匿名映射.csv", [{k: v for k, v in row.items() if k != "path"} for row in records])

    refs = read_csv(WORK / "output/nailong-dataset/manifest.csv")
    references = {}
    for round_number, split in [(1, "reference_nailong"), (2, "reference_naiwa")]:
        references[round_number] = [
            dict(label=r["id"], path=WORK / "output/nailong-dataset" / r["processed"])
            for r in refs if r["split"] == split
        ]
    practice = []
    choices = [("base", "B01"), ("step-600", "B01"), ("step-600", "N01"), ("step-400", "B02")]
    pilot = read_csv(MODEL / "samples/manifest.csv")
    for idx, (model, prompt) in enumerate(choices, 1):
        row = next(r for r in pilot if r["model"] == model and r["prompt"] == prompt)
        source = MODEL / "samples" / row["file"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() not in {r["sha256"] for r in records}
        practice.append(dict(label=f"练习 P{idx}", path=source,
                             prompt="奶龙，站姿，全身，正面，纯色背景" if prompt == "B01" else
                                    "奶龙，坐姿，全身，正面，纯色背景" if prompt == "B02" else "奶龙，手持红球，全身",
                             requirements="练习图片，分数写在临时纸上"))
    plans = []
    for rater in range(1, 5):
        folder = OUT / f"评分者{rater}"
        folder.mkdir(exist_ok=True)
        images = folder / "原图"
        images.mkdir(exist_ok=True)
        for row in records:
            shutil.copyfile(row["source"], images / f"{row['image_id']}.png")
        orders = [random.Random(202612050800 + rater * 10 + rnd).sample(records, len(records)) for rnd in (1, 2)]
        assert orders[0] != orders[1]
        pages1, count1 = build_book(folder / "第一轮_奶龙还原与质量.pdf", rater, 1, orders[0], references[1], practice)
        pages2, count2 = build_book(folder / "第二轮_奶蛙相似度.pdf", rater, 2, orders[1], references[2], practice)
        first = []
        for index, row in enumerate(orders[0], 1):
            task, checks = TASKS[row["prompt_id"]]
            first.append([
                index, row["image_id"], pages1[row["image_id"]], task, None, None, None, None,
                checks[0] if checks else "", None, checks[1] if checks else "", None,
                checks[2] if checks else "", None, None,
            ])
        second = [
            [index, row["image_id"], pages2[row["image_id"]], None, None, None, None]
            for index, row in enumerate(orders[1], 1)
        ]
        plans.append(dict(rater=rater, folder=str(folder), first=first, second=second,
                          pdf_pages=[count1, count2]))
        (folder / "开始评分.txt").write_text(
            f"你的评分者编号为 {rater}。\n\n"
            "1. 解压资料后，先打开第一轮 PDF，阅读规则、参考图和校准练习。\n"
            "2. 打开评分表.xlsx，在第一轮工作表按 PDF 顺序填写黄色单元格。\n"
            "3. 完成并保存第一轮后，再打开第二轮 PDF 和第二轮工作表。\n"
            "4. 图片编号与原图文件名一致。需要看细节时，打开原图文件夹中的对应 PNG。\n"
            "5. 把填写完成的评分表.xlsx 返回组织者，保留自己的原始分数。\n\n"
            "PDF 页码与表格页码一致。四位评分者各自独立评分。\n",
            encoding="utf-8-sig",
        )
    (TMP / "workbook-input.json").write_text(json.dumps(plans, ensure_ascii=False), encoding="utf-8")
    protocol = {
        "adapter": "curated-followup/caption-25/lora/pytorch_lora_weights.safetensors",
        "adapter_sha256": "10a7ea71a4b118745ab44a1ffc037e6b8b7c336c422899d8c7b794180d81689b",
        "images": 40, "identity_images": 32, "context_images": 8, "raters": 4,
        "training_images": 30, "training_steps": 1200, "text_lr": 3e-5,
        "inference": dict(sampler="DDIM", steps=30, cfg=7.5, lora_scale=1.0, negative_prompt=""),
        "group_selection": "User requested the current retained best candidate, not all formal experiment groups.",
        "randomization": "Stable shared anonymous IDs; independent fixed permutations for each rater and each round.",
        "limitations": ["Single adapter and training seed.", "Evaluation seeds were used in development.",
                       "Only two seeds per context prompt.", "No group comparison or dataset-size effect can be estimated."],
    }
    (private / "样本与方法.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    (private / "组织与汇总说明.txt").write_text(
        "四位评分者各评同一组 40 张图，共产生 160 份逐图评分记录。每张图的四份分数属于评分者重复评价。\n"
        "分发对应评分者的压缩包，组织者保留本文件夹。先用练习图校准第一轮尺度，各自完成第一轮后再做第二轮。\n"
        "四人返回同一份评分表，按匿名图片编号合并，保留原始评分和分歧。\n"
        "仅名字的 32 张为主要身份测试。四个情境各 2 张，逐情境报告。\n"
        "还原度、视觉质量、提示词遵循、奶蛙相似度、失败率分别报告。先算每图四人平均分，再按测试类型汇总。\n"
        "奶蛙相似度仅汇总适用记录，同时报告每图有效评分人数、有效图片数和失败数。\n"
        "如报告奶蛙式结果比例，事先约定可评价图的四人有效相似度均值至少为 4。以全部预定图片为分母，同时列出适用人数不足四人的图数。\n"
        "这份资料评价当前保留的 25% 详细 caption、主体优先 30 张图权重。正式数据量实验另有 600 张，属于底座与九个训练模型，每模型 60 张。\n"
        "当前 40 张为 32 张身份图和 8 张情境图，包含开发阶段种子。它们可以描述该模型表现，组间优劣和数据量效应仍需完整比较实验。\n"
        "第一轮多角色主角选择规则统一采用最大角色，面积接近选靠左者，备注记录多角色。\n",
        encoding="utf-8-sig",
    )
    print("Built four 40-image blinded packets with two rating rounds.")


if __name__ == "__main__":
    main()
