import fs from "node:fs/promises";
import path from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import assert from "node:assert/strict";
import {chromium} from "playwright";

const dir = path.dirname(fileURLToPath(import.meta.url));
const packages = JSON.parse(await fs.readFile(path.join(dir,"targeted-review-files.json"),"utf8"));
const profile = await fs.mkdtemp(path.join(dir,"targeted-browser-profile-"));
const context = await chromium.launchPersistentContext(profile, {
  executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe",
  headless: true,
  args: ["--disable-crash-reporter", "--disable-crashpad"],
  acceptDownloads: true,
  viewport: {width:1440,height:970},
});
const page = await context.newPage();
const errors = [];
const network = [];
page.on("pageerror", err => errors.push(err.message));
page.on("request", req => { if (/^https?:/.test(req.url())) network.push(req.url()); });
const progress = () => page.locator("#progress-label").textContent();
const select = (name,value) => page.locator(`input[name="${name}"][value="${value}"]`).check();
const download = async selector => {
  const pending = page.waitForEvent("download");
  await page.locator(selector).click();
  return pending;
};

try {
  const orders = [];
  for (const bundle of packages) {
    await page.goto(pathToFileURL(bundle.html).href);
    await page.waitForFunction(() => document.querySelector("#main-image").naturalWidth === 512);
    const data = JSON.parse(await page.locator("#rating-data").textContent());
    assert.equal(data.rater,bundle.rater);
    orders.push(data.orders.first.join(" "));
    assert.equal(new Set(data.orders.first).size,40);
    assert.equal(new Set(data.orders.second).size,13);
    assert.ok(data.orders.second.every(code => data.orders.first.includes(code)));
    assert.equal(Object.values(data.images).filter(image => image.fidelity).length,2);
    assert.equal(Object.values(data.images).filter(image => image.failure).length,8);
    assert.equal(Object.values(data.images).flatMap(image => image.checks).filter(Boolean).length,7);
    assert.deepEqual(data.anchors.filter(anchor=>!anchor.group).map(anchor=>anchor.label),["5 分端点样例","1 分端点样例"]);
    assert.equal(data.anchors.filter(anchor=>anchor.group==="高分").length,2);
    assert.equal(data.anchors.filter(anchor=>anchor.group==="低分").length,2);
    const middle = data.anchors.filter(anchor=>anchor.group==="3 分");
    assert.equal(middle.length,3);
    assert.ok(middle.every(anchor=>anchor.scores.filter(score=>score===3).length===3));
    assert.equal(await page.locator("#quality-anchors img").count(),2);
    assert.equal(await page.locator("#prior-anchors img").count(),3);
    assert.match(await progress(), /0 \/ 40/);
    assert.ok(await page.locator("#phase2").isDisabled());
  }
  assert.equal(new Set(orders).size,4);
  await page.goto(pathToFileURL(packages[0].html).href);
  await page.locator("#continue").click();
  await page.getByRole("button",{name:"放大视觉质量 5 分端点样例"}).click();
  assert.ok(await page.locator("#zoom").isVisible());
  await page.keyboard.press("Escape");
  await page.getByRole("button",{name:"高分 · 2 张"}).click();
  assert.equal(await page.locator("#prior-anchors img").count(),2);
  await page.getByRole("button",{name:"放大视觉质量 首轮 4–5 分"}).first().click();
  assert.match(await page.locator("#anchor-notes").textContent(),/4、5、4、4/);
  await page.keyboard.press("Escape");
  await page.getByRole("button",{name:"低分 · 2 张"}).click();
  assert.equal(await page.locator("#prior-anchors img").count(),2);
  await page.getByRole("button",{name:"3 分 · 3 张"}).click();
  assert.equal(await page.locator("#prior-anchors img").count(),3);
  await page.screenshot({path:path.join(dir,"targeted-review-enhanced-preview.png"),fullPage:true});
  await select("quality",4);
  const backup = await download("#export-json");
  const partial = await download("#export-csv");
  assert.match(partial.suggestedFilename(),/质量复评_未完成评分/);
  await page.reload();
  await page.locator("#continue").click();
  assert.ok(await page.locator('input[name="quality"][value="4"]').isChecked());
  page.on("dialog", dialog => dialog.accept());
  await page.locator("#import-file").setInputFiles({name:"backup.json",mimeType:"application/json",buffer:await fs.readFile(await backup.path())});
  await page.waitForFunction(() => document.querySelector("#message").textContent.includes("已恢复"));

  await page.evaluate(() => {
    const choose = (field,value) => document.querySelector(`input[name="${field}"][value="${value}"]`)?.click();
    for (let i=0;i<40;i++) {
      const jump=document.querySelector("#jump");
      jump.value=String(i);
      jump.dispatchEvent(new Event("change"));
      choose("quality",4);
      choose("fidelity",3);
      choose("failure",0);
      for(let j=0;j<3;j++) choose(`checks${j}`,1);
    }
  });
  assert.match(await progress(), /40 \/ 40/);
  await page.locator("#finish").click();
  assert.match(await progress(), /第二轮已完成 0 \/ 13/);
  assert.ok(await page.locator("#quality-guide").isHidden());
  await page.locator("#references").click();
  assert.equal(await page.locator("#reference-dialog img").count(),9);
  await page.locator("#reference-dialog [data-close]").click();
  await select("applicable",0);
  await page.locator("#field-reason").fill("测试缺失值");
  await page.evaluate(() => {
    for(let i=1;i<13;i++) {
      const jump=document.querySelector("#jump");
      jump.value=String(i);
      jump.dispatchEvent(new Event("change"));
      document.querySelector('input[name="applicable"][value="1"]').click();
      document.querySelector('input[name="similarity"][value="2"]').click();
    }
  });
  assert.match(await progress(), /13 \/ 13/);
  const finished = await download("#finish");
  assert.match(finished.suggestedFilename(),/质量复评_完整评分\.csv/);
  const [header,...rows] = (await fs.readFile(await finished.path(),"utf8")).trim().replace(/^\uFEFF/,"").split("\r\n").map(line=>line.split(","));
  const filled = column => rows.filter(row => row[header.indexOf(column)] !== "").length;
  assert.equal(rows.length,40);
  for (const [column,count] of Object.entries({quality:40,fidelity:2,failure_flag:8,naiwa_applicable:13,naiwa_similarity:12,naiwa_missing_reason:1,round1_complete:40,round2_complete:13})) {
    assert.equal(filled(column),count,column);
  }
  assert.equal([1,2,3].map(i=>filled(`check_${i}_score`)).reduce((a,b)=>a+b),7);
  await page.locator("#phase1").click();
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  assert.deepEqual(errors,[]);
  assert.deepEqual(network,[]);
  console.log("Four offline forms verified. Both anchors display and zoom. Full CSV contains exactly the targeted items. Reload, backup restore, and mobile width passed.");
} finally {
  await context.close();
}
