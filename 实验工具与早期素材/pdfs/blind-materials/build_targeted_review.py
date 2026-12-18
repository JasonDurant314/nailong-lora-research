"""Build four offline forms for the targeted re-rating of the development set."""

from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile

from PIL import Image, ImageDraw, ImageFont

from build_formal_html import image_data, template_for_formal


ROOT = Path.cwd()
TEMP = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
MODEL = OUTPUT / "nailong-sd15-pilot"
ORIGINAL = OUTPUT / "人工盲评_当前主配置"
DEST = OUTPUT / "人工复评_样例增强"
PRIVATE = DEST / "组织者保留"
RATERS = (1, 2, 3, 4)

ANCHORS = (
    (5, MODEL / "curated-followup/comparison/cfg-6_NAME_1798935131.png", "轮廓清楚，五官和肢体的衔接自然，无明显破损、粘连或伪影。"),
    (1, MODEL / "revision/name-mixed/comparison/name-1200_NAME_1479539742.png", "头部出现大面积空洞，面部结构缺失，嘴部和颈部边缘严重变形。"),
)
PRIOR_ANCHORS = (
    ("高分", "H015", "主体轮廓清楚，脸部与肢体结构清晰，背景边界自然。"),
    ("高分", "H029", "全身结构清楚，双臂与躯干连接自然，几乎无明显破损。"),
    ("3 分", "H022", "主体清楚，右侧肢体末端形状扭曲，边缘像被截断。"),
    ("3 分", "H012", "主体完整，眼周边缘和爪尖有明显变形。"),
    ("3 分", "H025", "主体和背景清楚，一侧手掌出现大片灰色缺损，颈侧有破片。"),
    ("低分", "H030", "双眼出现明显白块，脸部细节缺失，手部轮廓也有破损。"),
    ("低分", "H036", "脸部出现明显错位和大片切面，侧脸与手持物边缘衔接生硬。"),
)

GUIDE = """1. 解压 ZIP，用 Chrome 或 Edge 打开与本人编号对应的 HTML。网页可离线使用。
2. 评分前先看评分区旁的视觉质量 5 分、1 分图例，再查看首轮高分、3 分和低分样例。点图可放大并查看首轮四人实际给分。四个人独立打分。
3. 第一轮看 40 张，每张必填视觉质量。有额外表项的图片一起填完显示的项目。第二轮只对 13 张图重评奶蛙相似度。
4. 视觉质量看整幅图的清晰度和结构。3 分表示主体大体完整，但有明显缺陷。还原度、视觉质量与提示词遵循分别评价。
5. 两轮预计合计约 15–25 分钟，含阅读样例。可分段做，休息前点“备份进度 JSON”。网页会尝试在本浏览器自动保存。
6. 两轮均完成后，把文件名含“质量复评_完整评分”的 CSV 返回组织者。进度 JSON 可另存作备份。
"""


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def previous_scores():
    groups = defaultdict(list)
    for source in sorted((ROOT / "人工测评").iterdir()):
        if source.suffix == ".csv":
            contents = source.read_text(encoding="utf-8-sig")
        elif source.suffix == ".zip":
            with zipfile.ZipFile(source) as archive:
                paths = [p for p in archive.namelist() if p.endswith(".csv")]
                assert len(paths) == 1
                contents = archive.read(paths[0]).decode("utf-8-sig")
        else:
            continue
        for row in csv.DictReader(io.StringIO(contents)):
            assert row["round1_complete"] == row["round2_complete"] == "1"
            groups[row["image_id"]].append(row)
    assert len(groups) == 40
    assert all(len(group) == 4 and {int(r["rater_id"]) for r in group} == set(RATERS) for group in groups.values())
    return groups


def recheck_scope(mapping, previous):
    assert set(previous) == set(mapping)
    shuffled = sorted(previous)
    random.Random(121407).shuffle(shuffled)
    scope = {}
    for i, original_id in enumerate(shuffled, 1):
        ratings = previous[original_id]
        fidelity = [int(r["fidelity"]) for r in ratings]
        resemblance = [int(r["naiwa_similarity"]) for r in ratings]
        flags = {int(r["failure_flag"]) for r in ratings}
        checks = ["", "", ""]
        for position in range(1, 4):
            labels = {r[f"check_{position}"] for r in ratings}
            assert len(labels) == 1
            label = labels.pop()
            if label and len({int(r[f"check_{position}_score"]) for r in ratings}) > 1:
                checks[position - 1] = label
        code = f"Q{i:03d}"
        scope[code] = dict(original_id=original_id, fidelity=max(fidelity)-min(fidelity)>=3,
                           failure=len(flags)>1, naiwa=max(resemblance)-min(resemblance)>=2, checks=checks,
                           prompt=ratings[0]["prompt"])
    assert sum(r["fidelity"] for r in scope.values()) == 2
    assert sum(r["failure"] for r in scope.values()) == 8
    assert sum(r["naiwa"] for r in scope.values()) == 13
    assert sum(sum(map(bool, r["checks"])) for r in scope.values()) == 7
    assert sum(any(r["checks"]) for r in scope.values()) == 4
    return scope


def replace_once(template, before, after):
    assert template.count(before) == 1, before
    return template.replace(before, after)


def targeted_template():
    html = template_for_formal().replace("奶龙图片正式盲评", "奶龙图片质量复评")
    html = html.replace("_正式盲评_", "_质量复评_").replace("nailong-blind-html-v1", "nailong-quality-recheck-v1")
    html = html.replace("第一轮　角色与质量", "第一轮　质量与补评项")
    html = html.replace('  <button id="practice">校准练习</button>', '')
    html = html.replace('<button id="practice">校准练习</button>', '')
    html = re.sub(r'^<dialog id="practice-dialog"[^\n]+\n', '', html, flags=re.M)
    html = re.sub(r'^\$\("practice"\)\.addEventListener\("click",\(\)=>\{[\s\S]*?^\}\);\n', '', html, flags=re.M)
    html = html.replace('  $("practice").hidden = phase !== "first";\n', '')
    assert 'practice-dialog' not in html and '$("practice")' not in html
    html = replace_once(html, 'const total = data.orders.first.length;',
                        'const size = round => data.orders[round].length;')
    html = re.sub(r'(completed\("first"\)\s*(?:!==|===)\s*)total', r'\g<1>size("first")', html)
    html = html.replace('completed("second") === total', 'completed("second") === size("second")')
    html = html.replace('value.positions[round]>= total', 'value.positions[round]>= size(round)')
    html = html.replace('!Object.hasOwn(data.images,id)', '!order(round).includes(id)')
    html = html.replace('"　每轮 " + total + " 张，请按页面顺序独立评分"', '"　第一轮 40 张 · 第二轮 13 张"')
    html = re.sub(r'\btotal\b', 'size(phase)', html)

    html = replace_once(html, '</style>', '''.anchor-panel{background:#f5f8fb;border:1px solid #d6e0eb;border-radius:8px;padding:10px 12px;margin:0 0 16px}
.anchor-panel h2{font-size:16px;margin-bottom:6px}.quality-anchors{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.anchor-card{min-width:0}.anchor-card button{width:100%;display:block;text-align:left;padding:5px;margin-bottom:4px}
.anchor-card img{width:100%;height:clamp(100px,15vh,154px);object-fit:contain;display:block;background:#e8edf2;border-radius:4px}
.anchor-card strong{display:block;padding:3px 3px 0}.anchor-card .hint{font-size:13px;line-height:1.4;margin:0}
.prior-examples{margin-top:10px;padding-top:10px;border-color:#d6e0eb}.prior-examples summary{font-size:14px}
.anchor-filters{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}.anchor-filters button{font-size:13px;padding:4px 8px}
.anchor-filters button[aria-pressed="true"]{background:#234e80;color:white;border-color:#234e80}
.quality-anchors.prior-grid{grid-template-columns:repeat(auto-fit,minmax(min(106px,100%),1fr));gap:7px}
.prior-grid .anchor-card img{height:clamp(75px,10vh,106px)}.prior-grid .anchor-card strong{font-size:13px}
.anchor-notes{margin:9px 0 0;max-width:560px;color:#394d62}
@media(max-width:860px){.anchor-card img{height:112px}.anchor-panel{padding:9px 10px}}
</style>''')
    html = replace_once(html, '      <form id="form" novalidate></form>', '''      <aside id="quality-guide" class="anchor-panel" aria-labelledby="quality-guide-heading">
        <h2 id="quality-guide-heading">视觉质量样例</h2>
        <div id="quality-anchors" class="quality-anchors"></div>
        <details class="prior-examples" open>
          <summary>首轮真人评分样例 · 点图看分数和细节</summary>
          <div id="anchor-filters" class="anchor-filters" aria-label="首轮样例分组"></div>
          <div id="prior-anchors" class="quality-anchors prior-grid"></div>
        </details>
      </aside>
      <form id="form" novalidate></form>''')

    lines = '''    const image = data.images[id];
    return numberIn(a.quality,1,5)
      && (!image.fidelity || numberIn(a.fidelity,1,5))
      && (!image.failure || (numberIn(a.failure,0,1) && (a.failure !== 1 || Boolean(a.failureReason.trim()))))
      && image.checks.every((requirement,i) => !requirement || numberIn(a.checks[i],0,1));'''
    html,n = re.subn(r'    return numberIn\(a\.fidelity,1,5\)[\s\S]*?&& data\.images\[id\]\.checks\.every[^\n]+;', lines, html, count=1)
    assert n == 1
    html = replace_once(html, '  $("prompt-area").hidden = phase !== "first";',
                        '  $("prompt-area").hidden = phase !== "first" || !image.checks.some(Boolean);\n  $("quality-guide").hidden = phase !== "first";')
    before = html.index('    form.append(fieldset("奶龙还原度"')
    end = html.index('    form.append(textarea("备注", "notes"));', before)
    html = html[:before] + '''    form.append(fieldset("视觉质量", "quality", scale,
      "1 严重结构或成像缺陷 · 3 主体大体完整但有明显缺陷 · 5 清楚、结构协调且无明显伪影"));
    if (image.fidelity) form.append(fieldset("奶龙还原度", "fidelity", scale, "1 基本无法辨认 · 3 特征明显偏离 · 5 接近奶龙参考图"));
    if (image.failure) {
      form.append(fieldset("生成失败", "failure", [[0,"0　未达到失败标准"],[1,"1　生成失败"]],
        "无可辨认角色或主体严重损坏时记 1。主体清楚但与奶龙不像，体现在还原度。"));
      if (a.failure === 1) form.append(textarea("失败原因", "failureReason", true));
    }
    if (image.checks.some(Boolean)) {
      const title = document.createElement("h3");
      title.textContent = "本图待补评的提示词要求";
      form.append(title);
      image.checks.forEach((requirement,i) => {
        if (requirement) form.append(fieldset(requirement,"checks",[[0,"0　未完成或无法确认"],[1,"1　完成"]],"",i));
      });
    }
''' + html[end:]
    html = replace_once(html, '    "按本页面顺序独立评分。完成并保存第一轮后再做第二轮，保留自己的原始评分。"',
                        '    "每张图填写视觉质量，以及当前网页显示的补评项。请先看页面上的 5 分和 1 分图例，再按本页顺序独立评分。"')
    html = replace_once(html, '    const image=data.images[id], a=getAnswer("first",id), b=getAnswer("second",id);',
                        '    const image=data.images[id], a=getAnswer("first",id), b=getAnswer("second",id);\n    const secondPosition = data.orders.second.indexOf(id);')
    html = replace_once(html, '''    return [data.rater,id,index+1,data.orders.second.indexOf(id)+1,image.prompt,a.fidelity,a.quality,
      a.failure,a.failure===1?a.failureReason:"",image.checks[0]||"",image.checks.length>0?a.checks[0]:"",
      image.checks[1]||"",image.checks.length>1?a.checks[1]:"",image.checks[2]||"",image.checks.length>2?a.checks[2]:"",
      b.applicable,b.applicable===1?b.similarity:"",b.applicable===0?b.reason:"",a.notes,b.notes,
      complete("first",id)?1:0,complete("second",id)?1:0];''', '''    return [data.rater,id,index+1,secondPosition<0?"":secondPosition+1,image.prompt,image.fidelity?a.fidelity:"",a.quality,
      image.failure?a.failure:"",image.failure&&a.failure===1?a.failureReason:"",
      ...image.checks.flatMap((label,i)=>[label,label?a.checks[i]:""]),
      secondPosition<0?"":b.applicable,b.applicable===1?b.similarity:"",b.applicable===0?b.reason:"",a.notes,b.notes,
      complete("first",id)?1:0,secondPosition<0?"":(complete("second",id)?1:0)];''')
    html = replace_once(html, 'function openZoom(){', '''function anchorCard(anchor) {
  const card = document.createElement("div");
  card.className = "anchor-card";
  const button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-label", "放大视觉质量 " + anchor.label);
  const img = document.createElement("img");
  img.src = anchor.src;
  img.alt = "视觉质量 " + anchor.label;
  const scale = document.createElement("strong");
  scale.textContent = anchor.label;
  button.append(img,scale);
  button.addEventListener("click",()=>{
    $("zoom-label").textContent = "视觉质量 " + anchor.label;
    $("zoom-image").src = anchor.src;
    $("zoom-image").alt = img.alt;
    $("anchor-notes").textContent = anchor.scores
      ? "首轮四人评分 " + anchor.scores.join("、") + "。" + anchor.reason
      : anchor.reason;
    $("anchor-notes").hidden = false;
    $("zoom").showModal();
  });
  card.append(button);
  if (!anchor.scores) {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = anchor.reason;
    card.append(hint);
  }
  return card;
}
$("quality-anchors").append(...data.anchors.filter(anchor => !anchor.group).map(anchorCard));
const showAnchorGroup = group => {
  $("prior-anchors").replaceChildren(...data.anchors.filter(anchor => anchor.group===group).map(anchorCard));
  $("anchor-filters").querySelectorAll("button").forEach(button => button.setAttribute("aria-pressed",String(button.dataset.group===group)));
};
for (const group of ["高分","3 分","低分"]) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.group = group;
  button.textContent = group + " · " + data.anchors.filter(anchor => anchor.group===group).length + " 张";
  button.addEventListener("click",() => showAnchorGroup(group));
  $("anchor-filters").append(button);
}
showAnchorGroup("3 分");
function openZoom(){''')
    html = replace_once(html, '<img id="zoom-image" alt="当前待评图片大图"></dialog>',
                        '<img id="zoom-image" alt="当前待评图片大图"><p id="anchor-notes" class="anchor-notes" hidden></p></dialog>')
    html = replace_once(html, '$("zoom-label").textContent=currentId();$("zoom").showModal();',
                        '$("zoom-label").textContent=currentId();$("zoom-image").alt="当前待评图片大图";$("anchor-notes").hidden=true;$("zoom").showModal();')
    assert html.count("__RATING_DATA__") == 1
    return html


def anchor_preview(sources):
    canvas = Image.new("RGB", (1158, 1350), "#f2f5f8")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 24)
    copy = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    ordering = (sources[0], *[s for s in sources if s.get("group")=="高分"],
                *[s for s in sources if s.get("group")=="3 分"],
                sources[1], *[s for s in sources if s.get("group")=="低分"])
    assert len(ordering) == 9
    for i, row in enumerate(ordering):
        x,y = 20+380*(i%3), 12+446*(i//3)
        draw.text((x,y),row["label"],fill="#182b40",font=title)
        with Image.open(ROOT / row["source"]) as image:
            canvas.paste(image.convert("RGB").resize((358,358),Image.Resampling.LANCZOS),(x,y+40))
        sub = "首轮 " + "、".join(map(str,row["scores"])) if "scores" in row else "历史生成图 · 量表端点示例"
        draw.text((x,y+404),sub,fill="#283c53",font=copy)
    canvas.save(DEST/"质量评分样例.png")


def main():
    mapping = {row["image_id"]:row for row in csv_rows(ORIGINAL / "组织者保留/匿名映射.csv")}
    previous = previous_scores()
    scope = recheck_scope(mapping, previous)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    source_hashes = {row["sha256"] for row in mapping.values()}
    sources = []
    anchors = []
    for score, source, reason in ANCHORS:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert digest not in source_hashes
        label = f"{score} 分端点样例"
        sources.append(dict(score=score,label=label,source=source.relative_to(ROOT).as_posix(),sha256=digest))
        anchors.append(dict(label=label,src=image_data(source),reason=reason))
    prior_ids = {original_id for _,original_id,_ in PRIOR_ANCHORS}
    for group, original_id, reason in PRIOR_ANCHORS:
        ratings = sorted(previous[original_id], key=lambda row:int(row["rater_id"]))
        scores = [int(row["quality"]) for row in ratings]
        if group == "高分":
            assert min(scores) >= 4
            label = "首轮 4–5 分"
        elif group == "3 分":
            assert scores.count(3) >= 3
            label = "3 人给 3 分"
        else:
            assert min(scores) == 2 and max(scores) == 3
            label = "首轮 2–3 分"
        source = ORIGINAL/f"评分者1/原图/{original_id}.png"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert digest == mapping[original_id]["sha256"]
        sources.append(dict(group=group,label=label,original_image_id=original_id,scores=scores,source=source.relative_to(ROOT).as_posix(),sha256=digest))
        anchors.append(dict(group=group,label=label,scores=scores,src=image_data(source),reason=reason))
    anchor_preview(sources)
    reference = MODEL / "formal/blind/reference"
    refs = {label:[dict(id=path.stem,src=image_data(path)) for path in sorted((reference/f"reference_{label}").glob("*.png"))]
            for label in ("nailong","naiwa")}
    assert [len(refs[key]) for key in ("nailong","naiwa")] == [12,9]
    images = {}
    map_path = PRIVATE / "匿名映射与复评范围.csv"
    with map_path.open("w",encoding="utf-8-sig",newline="") as handle:
        fields = ("image_id","original_image_id","prompt_id","seed","quality","fidelity","failure","naiwa","quality_anchor","check_1","check_2","check_3")
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for code, row in scope.items():
            original_id = row["original_id"]
            original = mapping[original_id]
            path = ORIGINAL/f"评分者1/原图/{original_id}.png"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == original["sha256"]
            images[code] = {**{key:row[key] for key in ("prompt","checks","fidelity","failure")},"src":image_data(path)}
            writer.writerow(dict(image_id=code,original_image_id=original_id,prompt_id=original["prompt_id"],seed=original["seed"],quality=1,
                                 fidelity=int(row["fidelity"]),failure=int(row["failure"]),naiwa=int(row["naiwa"]),
                                 quality_anchor=int(original_id in prior_ids),
                                 **{f"check_{i}":name for i,name in enumerate(row["checks"],1)}))

    template = targeted_template()
    packages = []
    lock = {"thresholds":{"quality":"all","fidelity":"range >= 3","naiwa":"range >= 2","failure":"votes split","prompt_checks":"votes split per item"},
            "anchor_sources":sources,"orders":{}}
    for rater in RATERS:
        orders = {"first":list(scope),"second":[code for code,r in scope.items() if r["naiwa"]]}
        for index, order in enumerate(orders.values(),1):
            random.Random(912140 + 100*rater + index).shuffle(order)
        lock["orders"][rater] = orders
        fingerprint = hashlib.sha256(json.dumps({"rater":rater,"order":orders,"anchors":[s["sha256"] for s in sources]},sort_keys=True).encode()).hexdigest()[:20]
        data = dict(rater=rater,orders=orders,images=images,datasetId=fingerprint,anchors=anchors,references=refs)
        payload = json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
        folder = DEST/f"评分者{rater}"
        folder.mkdir(exist_ok=True)
        html = folder/f"评分者{rater}_质量复评.html"
        html.write_text(template.replace("__RATING_DATA__",payload),encoding="utf-8")
        guide = folder/"开始评分.txt"
        guide.write_text(f"评分者 {rater}\n\n{GUIDE}",encoding="utf-8-sig")
        zip_path = DEST/f"评分者{rater}_质量复评_样例增强.zip"
        with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
            for path in (html,guide):
                archive.write(path,path.relative_to(DEST).as_posix())
        with zipfile.ZipFile(zip_path) as archive:
            assert len(archive.namelist())==2 and archive.testzip() is None
        packages.append(dict(rater=rater,html=str(html),zip=str(zip_path),bytes=zip_path.stat().st_size))

    (PRIVATE/"复评范围与样例来源.json").write_text(json.dumps(lock,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (TEMP/"targeted-review-files.json").write_text(json.dumps(packages,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Four packages with 40 quality scores, 2 fidelity scores, 8 failure judgments, 7 prompt checks, and 13 Naiwa ratings per rater.")


if __name__ == "__main__":
    main()
