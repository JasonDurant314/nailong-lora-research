SetDirectory[DirectoryName[$InputFileName]];
data = Import["results.json", "RawJSON"];

ink = Black;
quiet = GrayLevel[0.50];
grid = GrayLevel[0.86];
font = "Times New Roman";
sizes = {10, 30, 60};
runs = data["fidelity_by_run"];
averages = Mean[runs];
points[values_] := Transpose[{sizes, values}];
label[value_, position_, offset_] := Inset[
  Style[NumberForm[value, {3, 2}], font, 10, Bold, ink], Offset[offset, position]];

chart := ListLinePlot[
  Join[points /@ runs, {points[averages]}],
  PlotStyle -> Join[ConstantArray[Directive[quiet, AbsoluteThickness[0.9]], 3],
    {Directive[ink, AbsoluteThickness[1.6]]}],
  Frame -> True, Axes -> False,
  FrameStyle -> Directive[ink, AbsoluteThickness[0.6]],
  FrameTicks -> {{{1, 2, 3, 4, 5}, None}, {sizes, None}},
  FrameLabel -> {{"Average Nailong likeness", None}, {"Number of training pictures", None}},
  LabelStyle -> Directive[ink, FontFamily -> font, FontSize -> 9],
  BaseStyle -> {FontFamily -> font},
  PlotRange -> {{5, 66}, {0.8, 5.05}}, PlotRangePadding -> None,
  PlotRangeClipping -> False, AspectRatio -> 0.50,
  ImageSize -> 405, ImagePadding -> {{55, 13}, {42, 11}},
  Prolog -> {Directive[ink, Dashed, AbsoluteThickness[0.7]],
    Line[{{5, data["baseline_fidelity"]}, {66, data["baseline_fidelity"]}}]},
  Epilog -> {
    ink, AbsolutePointSize[4.7], Point[points[averages]],
    MapThread[label[#1, #2, {0, 15}] &, {averages, points[averages]}],
    Inset[Style["Unchanged model  1.00", font, 9, ink], {10, 1.2}, Left]
  }
];

frac[x_, n_] := ToString[x] <> "/" <> ToString[n];
line[cells_] := StringRiffle[cells, " & "] <> " " <> StringRepeat[FromCharacterCode[92], 2];
saveTable[path_, format_, headings_, rows_] := Export[path,
  StringRiffle[Join[{"\\begin{tabularx}{\\linewidth}{" <> format <> "}", "\\toprule",
    line[headings], "\\midrule"}, line /@ rows, {"\\bottomrule", "\\end{tabularx}"}], "\n"],
  "Text", CharacterEncoding -> "UTF-8"];

quality = data["quality_agreement"];
before = quality["initial"];
after = quality["reassessment"];
qualityPercent[round_, measure_] := N[100 round[measure]/round["pairs"]];
percentLabel[x_] := ToString[NumberForm[x, {3, 1}]] <> "%";
agreementRow[heading_, measure_, y_] := Module[
  {start = qualityPercent[before, measure], end = qualityPercent[after, measure]},
  {Inset[Style[heading, font, 10, Bold, ink], {0, y + 0.36}, Left],
   grid, AbsoluteThickness[0.8], Line[{{0, y}, {100, y}}],
   ink, AbsoluteThickness[0.8], Line[{{start, y}, {end, y}}],
   AbsolutePointSize[5.5], ink, Point[{start, y}], Point[{end, y}],
   White, AbsolutePointSize[3.7], Point[{start, y}],
   Inset[Style[percentLabel[start], font, 9, ink], {start, y - 0.26}],
   Inset[Style[percentLabel[end], font, 9, Bold, ink], {end, y - 0.26}]}
];
agreementChart := Graphics[{
  grid, AbsoluteThickness[0.7], Table[Line[{{x, 0.27}, {x, 2.29}}], {x, 0, 100, 25}],
  agreementRow["Exactly the same score", "exact", 1.96],
  agreementRow["Scores within one point", "within_one", 0.91],
  Table[Inset[Style[ToString[x] <> "%", font, 8, ink], {x, 0.12}], {x, 0, 100, 25}]
}, PlotRange -> {{-3.5, 104}, {-0.05, 2.55}}, AspectRatio -> 0.35, ImageSize -> 405, ImagePadding -> 1];

contexts = data["prompt_checks"];
saveTable["prompt-table.tex", "@{}Xrrrr@{}",
  {"Prompt", "Unchanged", "10 pictures", "30 pictures", "60 pictures"},
  (Prepend[MapThread[frac, {#["passed"], #["total"]}], #["prompt"]] & /@ contexts)];

If[! TrueQ[tablesOnly],
  If[Export["quality-agreement.pdf", agreementChart, "PDF"] === $Failed, Exit[1]];
  If[Export["nailong-likeness.pdf", chart, "PDF"] === $Failed, Exit[1]]
];
