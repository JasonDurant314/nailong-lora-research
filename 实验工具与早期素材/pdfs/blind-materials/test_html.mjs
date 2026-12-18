import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import assert from "node:assert/strict";
import { chromium } from "playwright";

const base = path.dirname(fileURLToPath(import.meta.url));
const files = JSON.parse(await fs.readFile(path.join(base, "html-files.json"), "utf8"));
const browser = await chromium.launch({
  executablePath: "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  headless: true,
});
const context = await browser.newContext({ acceptDownloads: true, viewport: { width: 1400, height: 1000 } });
const page = await context.newPage();
const errors = [];
page.on("pageerror", error => errors.push(error.message));
const external = [];
page.on("request", request => { if (/^https?:/.test(request.url())) external.push(request.url()); });
const check = async (name, value) => page.locator(`input[name="${name}"][value="${value}"]`).check();
const getProgress = () => page.locator("#progress-label").textContent();
const exportFile = async (selector, name) => {
  const waiting = page.waitForEvent("download");
  await page.locator(selector).click();
  const download = await waiting;
  const output = path.join(base, name);
  await download.saveAs(output);
  return { path: output, suggested: download.suggestedFilename() };
};

try {
  for (const file of files) {
    await page.goto(pathToFileURL(file.html).href);
    await page.locator("#main-image").waitFor();
    assert.equal(await page.locator("#main-image").evaluate(image => image.complete && image.naturalWidth === 512), true);
    assert.equal(await page.locator("#phase2").isDisabled(), true);
    assert.equal(await page.locator("#finish").isDisabled(), true);
    assert.match(await getProgress(), /0 \/ 40/);
    const payload = await page.locator("#rating-data").textContent();
    const data = JSON.parse(payload);
    assert.equal(Object.keys(data.images).length, 40);
    assert.equal(data.references.nailong.length, 12);
    assert.equal(data.references.naiwa.length, 9);
    assert.equal(data.practice.length, 4);
    assert.equal(new Set(data.orders.first).size, 40);
    assert.notDeepEqual(data.orders.first, data.orders.second);
    assert.equal(Object.values(data.images).filter(image => image.checks.length === 0).length, 32);
    assert.equal((await page.locator("#rating-data").textContent()).includes("caption-25"), false);
    await page.locator("#references").click();
    assert.equal(await page.locator("#reference-dialog img").count(), 12);
    await page.locator("#reference-dialog [data-close]").click();
    await page.locator("#practice").click();
    assert.equal(await page.locator("#practice-dialog img").count(), 4);
    await page.locator("#practice-dialog [data-close]").click();
    await page.screenshot({ path: path.join(base, `html-rater-${file.rater}.png`), fullPage: true });
  }
  await page.goto(pathToFileURL(files[0].html).href);
  if (await page.locator("#resume").isVisible()) await page.locator("#continue").click();
  const id = await page.locator("#image-id").textContent();
  await check("fidelity", 4);
  await check("quality", 3);
  await check("failure", 1);
  assert.match(await getProgress(), /0 \/ 40/);
  await page.locator("#field-failureReason").fill("主体严重损坏，练习测试");
  await page.locator("#field-notes").fill("临时测试，随后恢复空白");
  assert.match(await getProgress(), /1 \/ 40/);
  const backup = await exportFile("#export-json", "test-progress.json");
  const partial = await exportFile("#export-csv", "test-partial.csv");
  assert.match(partial.suggested, /未完成/);
  await page.reload();
  assert.equal(await page.locator("#resume").isVisible(), true);
  await page.locator("#continue").click();
  assert.equal(await page.locator("#image-id").textContent(), id);
  assert.equal(await page.locator('input[name="fidelity"][value="4"]').isChecked(), true);
  await page.locator("#next").click();
  await page.locator("#previous").click();
  assert.equal(await page.locator("#field-failureReason").inputValue(), "主体严重损坏，练习测试");
  page.on("dialog", dialog => dialog.accept());
  await page.locator("#import-file").setInputFiles(backup.path);
  await page.waitForFunction(() => document.querySelector("#message").textContent.includes("已恢复"));

  for (let i = 0; i < 40; i++) {
    await page.locator("#jump").selectOption(String(i));
    await check("fidelity", 4);
    await check("quality", 4);
    await check("failure", 0);
    await page.locator("#field-notes").fill("");
    for (let j = 0; j < 3; j++) {
      const target = page.locator(`input[name="checks${j}"][value="1"]`);
      if (await target.count()) await target.check();
    }
  }
  assert.match(await getProgress(), /40 \/ 40/);
  assert.equal(await page.locator("#phase2").isEnabled(), true);
  await page.locator("#finish").click();
  assert.match(await getProgress(), /第二轮已完成 0/);
  assert.equal(await page.locator("#prompt-area").isHidden(), true);
  await page.locator("#references").click();
  assert.equal(await page.locator("#reference-dialog img").count(), 9);
  await page.locator("#reference-dialog [data-close]").click();
  for (let i = 0; i < 40; i++) {
    if (i > 0) await page.locator("#jump").selectOption(String(i));
    if (i === 0) {
      await check("applicable", 0);
      assert.equal(await page.locator('input[name="similarity"]').count(), 0);
      assert.match(await getProgress(), /0 \/ 40/);
      await page.locator("#field-reason").fill("无法判别主体");
    } else {
      await check("applicable", 1);
      await check("similarity", 2);
    }
  }
  assert.match(await getProgress(), /40 \/ 40/);
  const full = await exportFile("#finish", "test-complete.csv");
  assert.match(full.suggested, /完整评分/);
  await page.locator("#phase1").click();
  await page.locator("#jump").selectOption("6");
  await page.screenshot({ path: path.join(base, "html-desktop.png"), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), true);
  await page.screenshot({ path: path.join(base, "html-mobile.png"), fullPage: true });
  await page.setViewportSize({ width: 1400, height: 1000 });
  await page.locator("#main-image").click();
  assert.equal(await page.locator("#zoom").isVisible(), true);
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("#zoom").isHidden(), true);
  assert.deepEqual(errors, []);
  assert.deepEqual(external, []);
  const result = {raters: 4, images: 40, rounds: 2, fullUiScoring: "passed",
    localReload: "passed", jsonRecovery: "passed", csvExport: "passed",
    mobileOverflow: false, externalRequests: external, pageErrors: errors};
  await fs.writeFile(path.join(base, "html-test-results.json"), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
} finally {
  await browser.close();
}
