"""Package four self-contained offline HTML rating forms."""

import base64
import csv
import hashlib
import json
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path.cwd()
SOURCE = ROOT / "output/人工盲评_当前主配置"
OUT = ROOT / "output/人工盲评_HTML"
TEMP = Path(__file__).resolve().parent
MODEL = ROOT / "output/nailong-sd15-pilot"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def image_data(path):
    with Image.open(path) as image:
        assert image.size == (512, 512)
        assert image.format == "PNG"
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    OUT.mkdir(exist_ok=True)
    template = (TEMP / "rating.html").read_text(encoding="utf-8")
    mapping = {row["image_id"]: row for row in rows(SOURCE / "组织者保留/匿名映射.csv")}
    plans = json.loads((TEMP / "workbook-input.json").read_text(encoding="utf-8"))
    reference_rows = rows(ROOT / "output/nailong-dataset/manifest.csv")
    references = {}
    for key, split in [("nailong", "reference_nailong"), ("naiwa", "reference_naiwa")]:
        references[key] = [
            dict(id=row["id"], src=image_data(ROOT / "output/nailong-dataset" / row["processed"]))
            for row in reference_rows if row["split"] == split
        ]
    pilot_rows = rows(MODEL / "samples/manifest.csv")
    practice = []
    for i, (model, prompt) in enumerate([
        ("base", "B01"), ("step-600", "B01"), ("step-600", "N01"), ("step-400", "B02"),
    ], 1):
        row = next(row for row in pilot_rows if row["model"] == model and row["prompt"] == prompt)
        practice.append(dict(
            id=f"P{i}", src=image_data(MODEL / "samples" / row["file"]),
            prompt="奶龙，站姿，全身，正面，纯色背景" if prompt == "B01" else
                   "奶龙，坐姿，全身，正面，纯色背景" if prompt == "B02" else "奶龙，手持红球，全身",
        ))
    main_readme = """# 奶龙人工盲评 HTML 资料

每位评分者使用与自己编号相同的 HTML。四个人评价同一批 40 张匿名图片，显示顺序各自独立。每轮 40 张，第二轮重新打乱顺序。

## 开始评分

1. 解压自己的资料包，在 Chrome 或 Edge 中打开对应的 HTML。页面内已包含正式图片、参考图和练习图。
2. 点击“评分说明”和“查看奶龙参考图”，再用“校准练习”的四张图与其他评分者校准尺度。练习分数记在临时纸上。
3. 独立完成第一轮。每页看一张图，填写奶龙还原度、视觉质量、失败情况，以及该图列出的提示词要求。仅“奶龙”的图片没有额外动作要求。
4. 第一轮 40 张全部填完整后，点击“完成第一轮，进入第二轮”。查看奶蛙参考图后逐图填写适用性与奶蛙相似度。
5. 两轮完成后点击“导出评分 CSV”，把导出的“评分者编号_完整评分.csv”返回组织者。也可以同时发送备份 JSON。

## 保存和恢复

- 页面会尝试保存到当前浏览器的本地存储。下次打开同一份 HTML，点击“继续评分”恢复。
- 建议每完成约 10 张，或结束本次评分前，点击“备份进度 JSON”。换电脑、换浏览器或移动文件后，可点击“恢复进度”导入备份。
- 浏览器无法保存本地进度时，页面会提示立即备份 JSON。无痕窗口关闭后可能清除本地进度。
- 恢复文件会检查评分者编号、图片清单和分数范围。恢复前若已有进度，会要求确认替换。
- “导出评分 CSV”也能导出未完成记录，文件名会标注“未完成”，每行带两轮完成标记。继续评分可用 JSON 备份恢复。
- 同一份资料在一个浏览器窗口中评分。页面发现其他窗口更新了进度时，会提示继续最新进度。

## 评分口径

- 奶龙还原度与视觉质量各 1–5 分，分别评价。具体锚点在页面内。
- 提示词要求逐项记 0 或 1。无法确认完成的要求记 0。没有列出的要求留空。
- 无可辨认角色、严重损坏等记生成失败，并填写原因。可评价的畸形图仍照常评分。
- 多角色时，还原度及奶蛙相似度评价最大的目标角色。大小接近时选靠左者，备注写“多角色”。视觉质量评价整幅画面。
- 第二轮无法判别主体时选“无法评价”并写原因，相似度留空。可评价的畸形图仍打分。
- 正式评分各自独立完成，保留原始分数和分歧。

## 页面操作

点击图片可以放大。可用上一张、下一张、图片编号跳转和“下一张未完成”导航。已填分数会显示在返回的图片上。

页面在本机运行，评分数据保存在浏览器或自行导出的文件中。导出 CSV 使用 UTF-8 编码，包含评分者编号、图片编号、两轮顺序、提示词、各项评分、适用性、备注和完成标记，方便后续汇总。
"""
    (OUT / "README.md").write_text(main_readme, encoding="utf-8")
    manifests = []
    for plan in plans:
        rater = plan["rater"]
        folder = OUT / f"评分者{rater}"
        folder.mkdir(exist_ok=True)
        images = {}
        for row in plan["first"]:
            image_id = row[1]
            original = SOURCE / f"评分者{rater}/原图/{image_id}.png"
            assert hashlib.sha256(original.read_bytes()).hexdigest() == mapping[image_id]["sha256"]
            images[image_id] = dict(prompt=row[3], checks=[row[i] for i in (8, 10, 12) if row[i]],
                                    src=image_data(original))
        orders = dict(first=[row[1] for row in plan["first"]], second=[row[1] for row in plan["second"]])
        fingerprint = hashlib.sha256(json.dumps({
            "hashes": {key: mapping[key]["sha256"] for key in sorted(mapping)}, "orders": orders,
        }, sort_keys=True).encode()).hexdigest()[:20]
        payload = dict(rater=rater, datasetId=fingerprint, orders=orders, images=images,
                       references=references, practice=practice)
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        assert template.count("__RATING_DATA__") == 1
        html_path = folder / f"评分者{rater}_盲评.html"
        html_path.write_text(template.replace("__RATING_DATA__", content), encoding="utf-8")
        (folder / "README.md").write_text(
            f"# 评分者 {rater}\n\n打开本目录的“评分者{rater}_盲评.html”开始评分。\n\n" + main_readme,
            encoding="utf-8",
        )
        package = OUT / f"评分者{rater}_HTML盲评.zip"
        with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in (html_path, folder / "README.md"):
                archive.write(path, path.relative_to(OUT).as_posix())
        manifests.append(dict(rater=rater, html=str(html_path), fingerprint=fingerprint,
                              sha256=hashlib.sha256(html_path.read_bytes()).hexdigest()))
    (TEMP / "html-files.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Built four standalone HTML files with embedded images, references, scoring and CSV/JSON export.")


if __name__ == "__main__":
    main()
