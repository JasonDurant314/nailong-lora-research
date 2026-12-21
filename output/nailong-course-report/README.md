# 奶龙实验英文报告排版源文件

在本目录运行两次 `xelatex report.tex`，生成 `report.pdf` 并更新图表交叉引用。正文用 Times New Roman，中文用 SimSun，模型标识和链接用 Courier New。

目录里的统计图和表格由 Mathematica 根据 `results.json` 生成，可直接用于编译。`images` 包含正文使用的彩色参考图和实验原图。`image-appendix.pdf` 包含附录 B、C 的 280 张缩略图，编译时由 `report.tex` 自动插入并统一编号。修改统计数据后，用 Mathematica 分别运行 `figures.wls` 和 `metric-figures.wls`，再编译两次 LaTeX。Windows 上也可以用 `WolframKernel.exe -script` 运行这些脚本。本机使用的是 `D:\Wolfram\SystemFiles\Kernel\Binaries\Windows-x86-64\WolframKernel.exe`。
