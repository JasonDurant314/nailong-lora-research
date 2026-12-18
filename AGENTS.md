# 奶龙 LoRA 实验

当前最佳配置使用 25% 详细描述 caption、CFG `7.5` 和文本编码器学习率 `3e-5`。后续训练默认用主体优先的 30 张图，图片位于 `output/nailong-sd15-pilot/curated-pilot/data`，选图来源见同级的 `selection.csv`。caption 清单位于 `output/nailong-sd15-pilot/curated-followup/caption-25-data/metadata.jsonl`，当前最佳 LoRA 权重位于 `output/nailong-sd15-pilot/curated-followup/caption-25/lora/pytorch_lora_weights.safetensors`。

超参数消融使用同一批训练图和配对种子，每组只改一个超参数。身份测试的推理提示词只写「奶龙」。按 `output/奶龙微调实验方案_修订版.md` 的人工盲评口径优化，以奶龙还原度为主，分别记录视觉质量、提示词遵循、奶蛙相似度及失败标记。各指标单独报告，组别选择以人工评分指标为依据。

每轮出图完成后，在回复中直接展示本轮生成图片。批量实验用带组别和种子的对照图展示，并提供原图入口。
