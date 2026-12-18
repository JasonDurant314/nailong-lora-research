import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import assert from "node:assert/strict";
import { chromium } from "playwright";

const dir = path.dirname(fileURLToPath(import.meta.url));
const files = JSON.parse(await fs.readFile(path.join(dir, "formal-html-files.json"), "utf8"));
const profile = await fs.mkdtemp(path.join(dir, "formal-browser-profile-"));
const context = await chromium.launchPersistentContext(profile, {
  executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe",
  headless: true,
  args: ["--disable-crash-reporter", "--disable-crashpad"],
  acceptDownloads: true,
  viewport: {width: 1440, height: 950},
});
const page = await context.newPage();
const errors = [];
const external = [];
page.on("pageerror", error => errors.push(error.message));
page.on("request", request => { if (/^https?:/.test(request.url())) external.push(request.url()); });
const check = (name, value) => page.locator(`input[name="${name}"][value="${value}"]`).check();
const progress = () => page.locator("#progress-label").textContent();
const overlap = new Map();
const dataSets = new Set();
const download = async selector => {
  const waiting = page.waitForEvent("download");
  await page.locator(selector).click();
  return waiting;
};

try {
  for (const item of files) {
    await page.goto(pathToFileURL(item.html).href);
    await page.waitForFunction(() => document.querySelector("#main-image").naturalWidth === 512);
    assert.match(await progress(), /0 \/ 135/);
    assert.equal(await page.locator("#progress").getAttribute("max"), "135");
    assert.equal(await page.locator("#phase2").isDisabled(), true);
    const data = JSON.parse(await page.locator("#rating-data").textContent());
    assert.strictEqual(data.rater, item.rater);
    dataSets.add(data.datasetId);
    const ids = Object.keys(data.images);
    assert.equal(ids.length, 135);
    assert.deepEqual([...data.orders.first].sort(), ids.sort());
    assert.deepEqual([...data.orders.second].sort(), ids.sort());
    assert.notDeepEqual(data.orders.first, data.orders.second);
    assert.equal(data.references.nailong.length, 12);
    assert.equal(data.references.naiwa.length, 9);
    assert.equal(data.practice.length, 4);
    assert.equal(Object.values(data.images).filter(v => v.checks.length === 0 && v.prompt === "奶龙").length, 75);
    for (const id of ids) {
      assert.match(id, /^G\d{4}$/);
      assert.deepEqual(Object.keys(data.images[id]), ["prompt", "checks", "src"]);
      overlap.set(id, (overlap.get(id) ?? 0) + 1);
    }
  }
  assert.equal(dataSets.size, 4);
  assert.equal(overlap.size, 180);
  assert.ok([...overlap.values()].every(count => count === 3));

  await page.goto(pathToFileURL(files[0].html).href);
  await page.locator("#continue").click();
  await page.locator("#references").click();
  assert.equal(await page.locator("#reference-dialog img").count(), 12);
  await page.locator("#reference-dialog [data-close]").click();
  await page.locator("#practice").click();
  assert.equal(await page.locator("#practice-dialog img").count(), 4);
  await page.locator("#practice-dialog [data-close]").click();

  const firstId = await page.locator("#image-id").textContent();
  await check("fidelity", 1);
  await check("quality", 2);
  await check("failure", 1);
  assert.match(await progress(), /0 \/ 135/);
  await page.locator("#field-failureReason").fill("界面测试，主体损坏");
  const backup = await download("#export-json");
  assert.match(backup.suggestedFilename(), /正式盲评_评分进度/);
  const partial = await download("#export-csv");
  assert.match(partial.suggestedFilename(), /正式盲评_未完成评分/);
  await page.reload();
  await page.locator("#continue").click();
  assert.equal(await page.locator("#image-id").textContent(), firstId);
  assert.equal(await page.locator("#field-failureReason").inputValue(), "界面测试，主体损坏");
  page.on("dialog", dialog => dialog.accept());
  await page.locator("#import-file").setInputFiles({
    name: "progress.json", mimeType: "application/json", buffer: await fs.readFile(await backup.path()),
  });
  await page.waitForFunction(() => document.querySelector("#message").textContent.includes("已恢复"));

  await page.evaluate(() => {
    const choose = (name, value) => document.querySelector(`input[name="${name}"][value="${value}"]`).click();
    const jump = i => {
      const select = document.querySelector("#jump");
      select.value = String(i);
      select.dispatchEvent(new Event("change"));
    };
    for (let i = 0; i < 135; i++) {
      jump(i);
      choose("fidelity", 4);
      choose("quality", 4);
      choose("failure", 0);
      for (let j = 0; j < 3; j++) document.querySelector(`input[name="checks${j}"][value="1"]`)?.click();
    }
  });
  assert.match(await progress(), /135 \/ 135/);
  await page.locator("#finish").click();
  assert.match(await progress(), /第二轮已完成 0 \/ 135/);
  assert.ok(await page.locator("#prompt-area").isHidden());
  await page.locator("#references").click();
  assert.equal(await page.locator("#reference-dialog img").count(), 9);
  await page.locator("#reference-dialog [data-close]").click();
  await check("applicable", 0);
  await page.locator("#field-reason").fill("测试缺失值");
  await page.evaluate(() => {
    for (let i = 1; i < 135; i++) {
      const select = document.querySelector("#jump");
      select.value = String(i);
      select.dispatchEvent(new Event("change"));
      document.querySelector('input[name="applicable"][value="1"]').click();
      document.querySelector('input[name="similarity"][value="2"]').click();
    }
  });
  assert.match(await progress(), /135 \/ 135/);
  const complete = await download("#finish");
  assert.match(complete.suggestedFilename(), /正式盲评_完整评分\.csv$/);
  const csv = (await fs.readFile(await complete.path(), "utf8")).split("\r\n");
  assert.equal(csv.length, 136);
  assert.equal(csv.slice(1).filter(row => row.endsWith(",1,1")).length, 135);
  assert.equal(csv.slice(1).filter(row => row.includes("测试缺失值")).length, 1);
  await page.locator("#phase1").click();
  await page.setViewportSize({width: 390,height: 844});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1),true);
  await page.locator("#main-image").click();
  assert.ok(await page.locator("#zoom").isVisible());
  await page.keyboard.press("Escape");
  assert.ok(await page.locator("#zoom").isHidden());
  assert.deepEqual(errors,[]);
  assert.deepEqual(external,[]);
  console.log("Verified four offline forms, 180 images / 3 raters each, two completed rounds, CSV output, JSON restore, and mobile-width layout.");
} finally {
  await context.close();
}
