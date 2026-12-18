import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path("output/模型辅助盲评")
report = json.loads((OUT / "模型盲评统计.json").read_text(encoding="utf-8"))
runs = report["by_run"]
sizes = (10, 30, 60)
prompts = {"N01": "红球", "N02": "蓝帽", "N03": "阅读", "N04": "雪地"}
replicates = [[runs[f"r{r}-n{s}"]["ID"]["fidelity"]["mean"] for s in sizes] for r in (1,2,3)]

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
colors = ["#1e5f9a", "#177363", "#aa582b"]
for i, (results, color) in enumerate(zip(replicates, colors, strict=True), 1):
    ax.plot([1,2,3], results, label=f"Repetition {i}", color=color, marker="o", lw=1.4, ms=5.5, alpha=.90)
base = runs["base"]["ID"]["fidelity"]["mean"]
ax.axhline(base, linestyle="--", color="#63717d", label=f"Base model reference ({base:.2f})", lw=1.25)
ax.set(xlim=(.76,3.24), ylim=(.85,5.15), xticks=[1,2,3], xticklabels=sizes, yticks=[1,2,3,4,5],
       xlabel="Distinct Nailong training images", ylabel="Mean model-rated character fidelity")
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y", color="#e0e5eb", zorder=0)
ax.legend(frameon=False, loc="upper left", fontsize=9)
fig.savefig(OUT/"模型评分_数据量与还原度.png", dpi=220, facecolor="white")

print("model fidelity, quality, and resemblance for the name-only prompt")
for size in ("base", "10", "30", "60"):
    values=report["by_size"][size]["ID"]
    print(size, values["images"], *[round(values[k]["mean"],4) if values[k]["mean"] is not None else None for k in ("fidelity","quality","naiwa")],
          "Naiwa>=4",values["naiwa"]["at_least_4"],"valid",values["naiwa"]["images"],"failure", values["failure_any"], values["failure_all"])
for i, values in enumerate(replicates,1):
    print("repeat",i,values,"delta30-10",values[1]-values[0],"delta60-10",values[2]-values[0],"delta60-30",values[2]-values[1])
for size, values in zip(sizes,zip(*replicates,strict=True),strict=True):
    print("across repeats",size,mean(values),stdev(values))
for key, name in prompts.items():
    parts=[]
    for size in ("base", "10", "30", "60"):
        stats=report["by_size"][size][key]
        p=stats["checks_passed"]
        n=stats["checks_total"]
        parts.append(f"{p}/{n} ({p/n:.1%})")
    print(name, " | ".join(parts))
