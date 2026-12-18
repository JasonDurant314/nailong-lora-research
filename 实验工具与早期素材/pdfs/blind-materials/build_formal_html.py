"""Build the balanced, offline review packages from the locked formal outputs."""

import base64
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile

from PIL import Image, ImageChops


ROOT = Path.cwd()
TEMP = Path(__file__).resolve().parent
MODEL = ROOT / "output/nailong-sd15-pilot"
FORMAL = MODEL / "formal"
OUT = ROOT / "output/正式实验_四人盲评"
PRIVATE = OUT / "组织者保留"
RATERS = (1, 2, 3, 4)
TASKS = {
    "ID": ("奶龙", []),
    "N01": ("奶龙，手持红球，全身", ["手持球", "球为红色", "全身入画"]),
    "N02": ("奶龙，戴蓝帽，全身", ["戴着帽子", "帽子为蓝色", "全身入画"]),
    "N03": ("奶龙，坐着阅读打开的书", ["坐姿", "持有打开的书", "看向书本"]),
    "N04": ("奶龙，站在雪地里，全身", ["站姿", "地面覆盖积雪", "全身入画"]),
}

GUIDE = """1. 先解压，再用 Chrome 或 Edge 打开本文件夹中的 HTML。网页可离线使用。
2. 每轮 135 张，包括 75 张仅有角色名的图和 60 张情境图。两轮评分与校准预计合计约 70–110 分钟，可分段完成。
3. 正式评分前，查看固定参考图和 4 张校准练习图。之后请独立评分，各人的网页包含不同的图片组合和顺序。
4. 第一轮评奶龙还原度、视觉质量、生成失败，以及页面列出的提示词要求。第二轮用奶蛙参考图评相似度。可评价的畸形图也要打分。
5. 网页尝试在本浏览器自动保存。每次休息前点“备份进度 JSON”，可用“恢复进度”在换电脑或浏览器后继续。尽量保持 HTML 的位置不变。
6. 两轮均显示 135 / 135 后，点“两轮完成，导出 CSV”，把带“正式盲评_完整评分”的 CSV 返回组织者。JSON 可一并附上作为备份。
"""


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def image_data(path):
    with Image.open(path) as original:
        rgba = original.convert("RGBA")
        assert rgba.size == (512, 512)
        encoded = io.BytesIO()
        rgba.save(encoded, format="WEBP", lossless=True, method=3, exact=True)
        with Image.open(encoded) as decoded:
            assert not ImageChops.difference(rgba, decoded.convert("RGBA")).getbbox(alpha_only=False)
    return "data:image/webp;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sample(plan):
    cases = {task: [row for row in plan["cases"] if row["id"] == task] for task in TASKS}
    chosen = {task: prompts[:10 if task == "ID" else 2] for task, prompts in cases.items()}
    runs = ["base", *(row["run_id"] for row in plan["runs"])]
    random.Random(781602).shuffle(runs)
    key = {(r["run_id"],r["prompt_id"],int(r["seed"])):r for r in rows(FORMAL / "blind-key.csv")}
    selected = []
    for task_index, (task, prompts) in enumerate(chosen.items()):
        for seed_index, prompt in enumerate(prompts):
            # Offsets give each rater five omissions per context and 25 identity omissions.
            offset = (seed_index % 4 if seed_index < 8 else (seed_index - 8) * 2) if task == "ID" else task_index - 1 + 2 * seed_index
            for model_index, run in enumerate(runs):
                omitted = RATERS[(model_index + offset) % 4]
                selected.append({**key[(run,task,prompt["seed"])], "omitted_rater": omitted})
    assert len(selected) == len({r["image_id"] for r in selected}) == 180
    assert Counter(r["prompt_id"] for r in selected) == {"ID": 100, **{task: 20 for task in TASKS if task != "ID"}}
    for task_count in chosen.values():
        assert len(task_count) == len({p["seed"] for p in task_count})
    for rater in RATERS:
        assigned = [r for r in selected if r["omitted_rater"] != rater]
        assert Counter(r["prompt_id"] for r in assigned) == {"ID": 75, **{task: 15 for task in TASKS if task != "ID"}}
        assert all(sum(r["run_id"] == run and r["prompt_id"] == "ID" for r in assigned) in (7,8) for run in runs)
    return selected, chosen


def template_for_formal():
    template = (TEMP / "rating.html").read_text(encoding="utf-8")
    template = template.replace('id="progress" max="40"', 'id="progress" max="1"')
    template = template.replace('const $ = id', 'const total = data.orders.first.length;\nconst $ = id')
    template = template.replace(' + " / 40"', ' + " / " + total')
    template = template.replace(' + " / 40 张"', ' + " / " + total + " 张"')
    template = template.replace('　每轮 40 张，请按页面顺序独立评分', '　每轮 " + total + " 张，请按页面顺序独立评分')
    template = template.replace('本轮 40 张已全部完成。', '本轮 " + total + " 张已全部完成。')
    template = re.sub(r'(===|!==|>=|<=|%)\s*40\b', lambda m: m[1] + ' total' if m[1] != '%' else '%total', template)
    template = template.replace('  $("progress").value = count;', '  $("progress").max = total;\n  $("progress").value = count;')
    template = template.replace('"_完整评分"', '"_正式盲评_完整评分"').replace('"_未完成评分"','"_正式盲评_未完成评分"')
    template = template.replace('"_评分进度.json"','"_正式盲评_评分进度.json"')
    template = template.replace('奶龙图片人工盲评', '奶龙图片正式盲评')
    assert not re.search(r'(?:===|!==|>=|<=|%)\s*40\b|40 张| / 40"', template)
    assert template.count("__RATING_DATA__") == 1
    return template


def refs_and_practice():
    refs = {
        label: [dict(id=path.stem,src=image_data(path)) for path in sorted((FORMAL / "blind/reference" / name).glob("*.png"))]
        for label,name in (("nailong","reference_nailong"),("naiwa","reference_naiwa"))
    }
    assert [len(refs["nailong"]),len(refs["naiwa"])] == [12,9]
    options = rows(MODEL / "samples/manifest.csv")
    exercises = [("base","B01","奶龙，站姿，全身，正面，纯色背景"),
                 ("step-600","B01","奶龙，站姿，全身，正面，纯色背景"),
                 ("step-600","N01",TASKS["N01"][0]),
                 ("step-400","B02","奶龙，坐姿，全身，正面，纯色背景")]
    practice = []
    for index, (model, task, prompt) in enumerate(exercises,1):
        row = next(r for r in options if r["model"] == model and r["prompt"] == task)
        practice.append(dict(id=f"P{index}",src=image_data(MODEL / "samples" / row["file"]),prompt=prompt))
    return refs, practice


def main():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    plan = json.loads((FORMAL / "plan.json").read_text(encoding="utf-8-sig"))
    selected, chosen = sample(plan)
    orders = {}
    for rater in RATERS:
        eligible = sorted(r["image_id"] for r in selected if r["omitted_rater"] != rater)
        orders[rater] = {}
        for round_num, phase in enumerate(("first","second"),1):
            shuffled = eligible.copy()
            random.Random(881602 + rater * 100 + round_num).shuffle(shuffled)
            orders[rater][phase] = shuffled
    groups = sorted(selected,key=lambda r:r["image_id"])
    with (PRIVATE / "匿名映射与评分分配.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=[*groups[0],"assigned_raters"])
        writer.writeheader()
        for row in groups:
            writer.writerow({**row,"assigned_raters":" ".join(str(r) for r in RATERS if r != row["omitted_rater"])})
    lock = {"rule":"First ten ID seeds and first two seeds per N01–N04 in locked plan order, across all nine adapters and the base.",
            "seeds":{task:[r["seed"] for r in cases] for task,cases in chosen.items()},
            "run_count":10,"image_count":180,"ratings_per_image":3,"raters":4,
            "plan_sha256":hashlib.sha256((FORMAL / "plan.json").read_bytes()).hexdigest(),"orders":orders}
    write_json(PRIVATE / "样本与顺序锁定.json",lock)
    print("Locked 180 images and four balanced sets of 135.",flush=True)

    template = template_for_formal()
    refs, practice = refs_and_practice()
    images = {}
    for row in groups:
        prompt, checks = TASKS[row["prompt_id"]]
        images[row["image_id"]] = dict(prompt=prompt,checks=checks,src=image_data(FORMAL / "results/images" / row["file"]))
    manifests = []
    for rater, order in orders.items():
        rater_folder = OUT / f"评分者{rater}"
        rater_folder.mkdir(exist_ok=True)
        assigned = {code:images[code] for code in sorted(order["first"])}
        fingerprint = hashlib.sha256(json.dumps({"plan":lock["plan_sha256"],"order":order},sort_keys=True).encode()).hexdigest()[:20]
        payload = dict(rater=rater,datasetId=fingerprint,orders=order,images=assigned,references=refs,practice=practice)
        body = json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
        html = rater_folder / f"评分者{rater}_正式盲评.html"
        html.write_text(template.replace("__RATING_DATA__",body),encoding="utf-8")
        guide = rater_folder / "开始评分.txt"
        guide.write_text(f"评分者 {rater}\n\n{GUIDE}",encoding="utf-8-sig")
        package = OUT / f"评分者{rater}_正式盲评.zip"
        with zipfile.ZipFile(package,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
            for path in (html,guide):
                archive.write(path,path.relative_to(OUT).as_posix())
        with zipfile.ZipFile(package) as archive:
            assert sorted(archive.namelist()) == sorted(path.relative_to(OUT).as_posix() for path in (html,guide))
            assert archive.testzip() is None
        manifests.append(dict(rater=rater,html=str(html),zip=str(package),bytes=package.stat().st_size))
        print(f"Prepared {rater}: {package.stat().st_size / 1024**2:.1f} MiB",flush=True)
    write_json(TEMP / "formal-html-files.json",manifests)


if __name__ == "__main__":
    main()
