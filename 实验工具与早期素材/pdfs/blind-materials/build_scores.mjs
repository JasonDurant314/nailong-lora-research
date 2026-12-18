import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const base = path.dirname(fileURLToPath(import.meta.url));
const input = JSON.parse(await fs.readFile(path.join(base, "workbook-input.json"), "utf8"));
const firstHeaders = ["顺序", "图片编号", "PDF页码", "提示词", "奶龙还原度1-5", "视觉质量1-5",
  "失败0或1", "失败原因", "要求1", "得分1", "要求2", "得分2", "要求3", "得分3", "备注"];
const secondHeaders = ["顺序", "图片编号", "PDF页码", "适用性0或1", "奶蛙相似度1-5", "不适用原因", "备注"];

function validation(sheet, range, low, high) {
  sheet.dataValidations.add({
    range, rule: { type: "whole", operator: "between", formula1: low, formula2: high },
  });
}

function populate(workbook, name, title, note, headers, rows) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  const endCol = String.fromCharCode(64 + headers.length);
  const lastRow = rows.length + 4;
  sheet.getRange(`A1:${endCol}${lastRow}`).format.font = { name: "Microsoft YaHei", size: 10, color: "#243044" };
  sheet.getRange("A1").values = [[title]];
  sheet.getRange("A1").format.font = { name: "Microsoft YaHei", size: 14, bold: true, color: "#243044" };
  sheet.getRange("A2").values = [[note]];
  sheet.getRange("A2").format.font = { name: "Microsoft YaHei", size: 10, color: "#596575" };
  sheet.getRange(`A4:${endCol}4`).values = [headers];
  sheet.getRange(`A5:${endCol}${lastRow}`).values = rows;
  sheet.getRange(`A4:${endCol}4`).format = {
    fill: "#283B50", font: { name: "Microsoft YaHei", size: 10, bold: true, color: "#FFFFFF" },
    rowHeight: 34, horizontalAlignment: "center", verticalAlignment: "center", wrapText: true,
  };
  sheet.getRange(`A5:${endCol}${lastRow}`).format.rowHeight = 38;
  sheet.getRange(`A5:${endCol}${lastRow}`).format.verticalAlignment = "center";
  sheet.getRange(`A5:C${lastRow}`).format.fill = "#F0F3F6";
  sheet.getRange(`A1:A${lastRow}`).format.columnWidth = 8;
  sheet.getRange(`B1:B${lastRow}`).format.columnWidth = 12;
  sheet.getRange(`C1:C${lastRow}`).format.columnWidth = 11;
  sheet.freezePanes.freezeRows(4);
  sheet.freezePanes.freezeColumns(2);
  return sheet;
}

for (const item of input) {
  const workbook = Workbook.create();
  const first = populate(workbook, "第一轮", `评分者${item.rater} · 第一轮`,
    "按第一轮 PDF 顺序评分。填写黄色单元格。空白要求项的得分留空。",
    firstHeaders, item.first);
  for (const [column, width] of [["D", 38], ["E", 17], ["F", 17], ["G", 13], ["H", 25],
    ["I", 17], ["J", 10], ["K", 17], ["L", 10], ["M", 17], ["N", 10], ["O", 30]]) {
    first.getRange(`${column}1:${column}44`).format.columnWidth = width;
  }
  first.getRange("D5:D44").format.wrapText = true;
  for (const column of ["E", "F", "G", "H", "O"]) {
    first.getRange(`${column}5:${column}44`).format.fill = "#FFF2CC";
  }
  validation(first, "E5:F44", 1, 5);
  validation(first, "G5:G44", 0, 1);
  item.first.forEach((row, i) => {
    for (const [labelIndex, col] of [[8, "J"], [10, "L"], [12, "N"]]) {
      const range = `${col}${i + 5}`;
      first.getRange(range).format.fill = row[labelIndex] ? "#FFF2CC" : "#E9EDF1";
      if (row[labelIndex]) validation(first, range, 0, 1);
    }
  });
  const second = populate(workbook, "第二轮", `评分者${item.rater} · 第二轮`,
    "完成第一轮后再评分。适用填1并打分。无法判别填0，相似度留空并写原因。",
    secondHeaders, item.second);
  for (const [column, width] of [["D", 17], ["E", 22], ["F", 40], ["G", 40]]) {
    second.getRange(`${column}1:${column}44`).format.columnWidth = width;
  }
  second.getRange("D5:G44").format.fill = "#FFF2CC";
  validation(second, "D5:D44", 0, 1);
  validation(second, "E5:E44", 1, 5);
  workbook.recalculate();
  const inspection = await workbook.inspect({
    kind: "region", sheetId: "第一轮", range: "A4:G7", maxChars: 1200,
    tableMaxRows: 4, tableMaxCols: 7,
  });
  console.log(`Rater ${item.rater} inspected ${inspection.ndjson.length} characters.`);
  for (const [name, region] of [["第一轮", "A1:G9"], ["第二轮", "A1:G9"]]) {
    const preview = await workbook.render({ sheetName: name, range: region, scale: 1.4, format: "png" });
    await fs.writeFile(path.join(base, `rater-${item.rater}-${name}.png`),
      new Uint8Array(await preview.arrayBuffer()));
  }
  const exported = await SpreadsheetFile.exportXlsx(workbook);
  await exported.save(path.join(item.folder, "评分表.xlsx"));
}
console.log("Exported four workbooks with two independently ordered rating sheets.");
