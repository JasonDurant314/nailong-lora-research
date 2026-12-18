SetDirectory[DirectoryName[$InputFileName]];
data = Import["results.json", "RawJSON"]["supplementary_metrics"];
groups = data["by_group"];
trials = data["by_run"];
sizes = {10, 30, 60};
font = "Times New Roman";

decimal[x_, digits_] := ToString[NumberForm[N[x], {5, digits}, NumberPadding -> {"", "0"}]];
percent[{passed_, total_}] := N[100 passed/total];
points[values_] := Transpose[{sizes, values}];

plot[metric_, title_, axis_, scale_, ticks_, format_, convert_, labelLift_] := Module[
  {series, means, baseline, baselineCaption, labelPositions},
  series = points /@ Map[convert[#[metric]] &, trials, {2}];
  means = points[convert[#[metric]] & /@ Rest[groups]];
  baseline = convert[First[groups][metric]];
  baselineCaption = "Unchanged  " <> format[baseline];
  labelPositions = Offset[{0, 11}, #] & /@ means;
  labelPositions = Switch[metric,
    "quality", ReplacePart[labelPositions, 3 -> {60, 3.55}],
    "prompt_checks", Transpose[{sizes, {57, 68, 68}}],
    _, labelPositions];
  ListLinePlot[Join[series, {means}],
    PlotStyle -> Join[ConstantArray[Directive[GrayLevel[0.53], AbsoluteThickness[0.8]], 3],
      {Directive[Black, AbsoluteThickness[1.5]]}],
    Frame -> True, Axes -> False,
    FrameStyle -> Directive[Black, AbsoluteThickness[0.6]],
    FrameTicks -> {{ticks, None}, {sizes, None}},
    FrameLabel -> {{axis, None}, {"Number of training pictures", None}},
    PlotLabel -> Style[title, font, 12, Bold],
    LabelStyle -> Directive[Black, FontFamily -> font, FontSize -> 10],
    BaseStyle -> {FontFamily -> font},
    PlotRange -> {{5, 66}, scale}, PlotRangePadding -> None,
    PlotRangeClipping -> False, AspectRatio -> 0.52, ImageSize -> 310,
    ImagePadding -> {{49, 12}, {39, 24}},
    Prolog -> {Directive[Black, Dashed, AbsoluteThickness[0.65]], Line[{{5, baseline}, {66, baseline}}]},
    Epilog -> {Black, AbsolutePointSize[4.7], Point[means],
      MapThread[Inset[Style[format[Last[#1]], font, 10, Bold], #2] &, {means, labelPositions}],
      Inset[Style[baselineCaption, font, 9], Offset[{0, labelLift}, {10, baseline}], Left]}
  ]
];

scoreLabel[x_] := decimal[x, 2];
percentageLabel[x_] := decimal[x, 1] <> "%";
plots := GraphicsGrid[{
  {plot["quality", "(a) Visual Quality", "Mean score", {0.85, 5.06}, Range[5], scoreLabel, Identity, 9],
   plot["naiwa", "(b) Naiwa Resemblance", "Mean score", {0.85, 5.06}, Range[5], scoreLabel, Identity, 10]},
  {plot["prompt_checks", "(c) Prompt Following", "Successful checks (%)", {-3, 114}, Range[0, 100, 25], percentageLabel, percent, 16],
   plot["failure_any", "(d) Failure Flags", "Images flagged (%)", {-3, 106}, Range[0, 100, 25], percentageLabel, percent, -8]}
}, Spacings -> {7, 5}, ImageSize -> 630];

fraction[{count_, total_}] := ToString[count] <> "/" <> ToString[total];
row[heading_, values_] := StringRiffle[Prepend[values, heading], " & "] <> " " <> StringRepeat[FromCharacterCode[92], 2];
table = {
  "\\begin{tabularx}{\\linewidth}{@{}Xrrrr@{}}", "\\toprule",
  row["Measure", {"Unchanged", "10 pictures", "30 pictures", "60 pictures"}], "\\midrule",
  row["Nailong likeness (mean out of 5)", scoreLabel[#["likeness"]] & /@ groups],
  row["Visual quality (mean out of 5)", scoreLabel[#["quality"]] & /@ groups],
  row["Naiwa resemblance (mean out of 5)", scoreLabel[#["naiwa"]] & /@ groups],
  row["Name-only images assessable for Naiwa", fraction[{#["naiwa_valid"], #["name_only_images"]}] & /@ groups],
  row["Successful checks across four scene prompts", fraction[#["prompt_checks"]] & /@ groups],
  row["Images flagged in at least one session", fraction[#["failure_any"]] & /@ groups],
  row["Images flagged in all three sessions", fraction[#["failure_all"]] & /@ groups],
  "\\bottomrule", "\\end{tabularx}"
};
If[Export["metric-summary.tex", StringRiffle[table, "\n"], "Text", CharacterEncoding -> "UTF-8"] === $Failed, Exit[1]];
If[Export["additional-metrics.pdf", plots, "PDF"] === $Failed, Exit[1]];
