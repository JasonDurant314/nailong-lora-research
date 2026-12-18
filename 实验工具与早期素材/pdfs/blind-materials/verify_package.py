import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import fitz
import openpyxl

ROOT = Path("output/人工盲评_当前主配置").resolve(strict=True)
TEMP = Path(__file__).resolve().parent
plans = json.loads((TEMP / "workbook-input.json").read_text(encoding="utf-8"))
with (ROOT / "组织者保留/匿名映射.csv").open(encoding="utf-8-sig", newline="") as handle:
    mapping = {row["image_id"]: row for row in csv.DictReader(handle)}
assert len(mapping) == 40
assert len({row["sha256"] for row in mapping.values()}) == 40
orders = []
for plan in plans:
    rater = plan["rater"]
    folder = ROOT / f"评分者{rater}"
    book = openpyxl.load_workbook(folder / "评分表.xlsx")
    assert book.sheetnames == ["第一轮", "第二轮"]
    for sheet, expected in zip(book, [plan["first"], plan["second"]], strict=True):
        assert sheet.max_row == 44 and sheet.freeze_panes == "C5"
        actual = list(sheet.iter_rows(min_row=5, max_row=44, values_only=True))
        assert [row[1] for row in actual] == [row[1] for row in expected]
        assert set(row[1] for row in actual) == set(mapping)
        orders.append(tuple(row[1] for row in actual))
        assert all(row[0] == index for index, row in enumerate(actual, 1))
    for row in book["第一轮"].iter_rows(min_row=5, max_row=44, values_only=True):
        for index in (4, 5, 6, 7, 9, 11, 13, 14):
            assert row[index] is None
        record = mapping[row[1]]
        if record["prompt_id"] == "ID":
            assert all(row[index] is None for index in (8, 10, 12))
    for row in book["第二轮"].iter_rows(min_row=5, max_row=44, values_only=True):
        assert all(value is None for value in row[3:])
    for round_no, filename, rows, start in [
        (1, "第一轮_奶龙还原与质量.pdf", plan["first"], 6),
        (2, "第二轮_奶蛙相似度.pdf", plan["second"], 5),
    ]:
        document = fitz.open(folder / filename)
        assert len(document) == plan["pdf_pages"][round_no - 1]
        sequence = []
        for page_no in range(start, len(document) + 1):
            page = document[page_no - 1]
            content = page.get_text()
            ids = re.findall(r"\bH\d{3}\b", content)
            sequence.extend(ids)
            for image_id in ids:
                row = next(row for row in rows if row[1] == image_id)
                assert row[2] == page_no
            for block in page.get_text("blocks"):
                assert block[0] >= 20 and block[1] >= 10 and block[2] <= 575 and block[3] <= 833
        assert sequence == [row[1] for row in rows]
        all_text = "".join(page.get_text() for page in document)
        assert all(term not in all_text for term in ("caption-25", "baseline25", "CFG", "988", "safetensors"))
    for image_id, row in mapping.items():
        path = folder / "原图" / f"{image_id}.png"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    with zipfile.ZipFile(folder / "评分表.xlsx") as archive:
        for name in archive.namelist():
            if name.endswith(".xml"):
                source = archive.read(name).decode("utf-8")
                assert "caption-25" not in source and "baseline25" not in source
    sidecar = folder / "评分表.xlsx.inspect.ndjson"
    if sidecar.exists():
        assert sidecar.resolve().parent == folder
        sidecar.unlink()
    allowed = [folder / "开始评分.txt", folder / "评分表.xlsx",
               folder / "第一轮_奶龙还原与质量.pdf", folder / "第二轮_奶蛙相似度.pdf",
               *sorted((folder / "原图").glob("*.png"))]
    assert len(allowed) == 44
    package = ROOT / f"评分者{rater}_盲评资料.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in allowed:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(package) as archive:
        assert len(archive.namelist()) == 44 and archive.testzip() is None
        assert all("组织者" not in name and "映射" not in name for name in archive.namelist())
    print(f"Rater {rater}: 40 originals, two 40-row rating rounds, verified PDF links, ZIP {package.stat().st_size:,} bytes.")
assert len(set(orders)) == 8
(ROOT / "组织者保留/制作核验.json").write_text(json.dumps({
    "raters": 4, "unique_images": 40, "independent_orders": 8, "pdf_booklets": 8,
    "blank_rating_rows": 320, "score_workbooks": 4,
    "all_image_hashes_and_pdf_page_references_verified": True,
    "all_rating_fields_blank": True, "public_packages_contain_no_group_key": True,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print("All four blinded packages passed verification.")
