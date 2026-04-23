# ImageCLEF 2026 MultimodalReasoning 实验记录

## 1. 当前结论

当前仓库已经完成：

- 四个任务的可提交 `submission.json`
- OpenQA 的真实 `train -> holdout` 对比实验
- `baseline / prompt 修正版 / prompt + QLoRA` 三组对比

当前推荐提交文件：

| Task | 推荐方案 | 提交文件 |
| :--- | :--- | :--- |
| `visual_mcq` | Qwen2.5-VL-3B baseline | `submissions/visual_mcq/20260423_105810_qwen25vl3b_baseline_v2fix/submission.json` |
| `textual_mcq` | Qwen2.5-VL-3B baseline | `submissions/textual_mcq/20260423_105810_qwen25vl3b_baseline_v2fix/submission.json` |
| `visual_openqa` | `prompt_fix_v1 + shared QLoRA adapter` | `submissions/visual_openqa/20260423_212200_final_visual_openqa_promptfix_sharedqlora_r16_e2_p200704/submission.json` |
| `textual_openqa` | `prompt_fix_v1 + task-specific QLoRA adapter` | `submissions/textual_openqa/20260423_210500_final_textual_openqa_promptfix_qlora_r16_e2_p501760/submission.json` |

说明：

- 四份推荐提交文件都带时间戳命名。
- `visual_openqa` 最终提交没有使用单独 visual QLoRA，因为在当前 `RTX 3090 24GB + Windows` 环境下任务级训练 OOM；最终采用了在 holdout 上验证更优的共享 OpenQA adapter。

---

## 2. 任务与官方指标

本任务不是图像生成任务，而是“看题图答题”任务。

| Task | 类型 | 输出 | 官方指标 |
| :--- | :--- | :--- | :--- |
| `visual_mcq` | 多项选择 | `A/B/C/D/E` | `accuracy` |
| `textual_mcq` | 多项选择 | `A/B/C/D/E` | `accuracy` |
| `visual_openqa` | 开放问答 | 文本答案 | `BLEU Avg / ROUGE-L / METEOR / COMET` |
| `textual_openqa` | 开放问答 | 文本答案 | `BLEU Avg / ROUGE-L / METEOR / COMET` |

OpenQA 评测脚本：

- `2026/src/evaluation/evaluate_qa.py`

OpenQA 记录指标：

- `bleu_avg`
- `rouge_l`
- `meteor`
- `comet_overall`
- 按语言 COMET：`comet_bg / comet_zh / comet_hr / comet_en / comet_it / comet_sr`

说明：

- MCQ 的公开 test 集没有 gold，所以本地不能算真实 `accuracy`，目前只能做格式校验和答案分布检查。
- OpenQA 的 `dev/test` 标签也是 `HIDDEN`，不能当真实开发集性能。

---

## 3. 为什么不用官方 dev 做真实性能

已确认以下事实：

| Split | `visual_openqa` | `textual_openqa` |
| :--- | :--- | :--- |
| `train` | 有真实答案 | 有真实答案 |
| `dev` | `HIDDEN` | `HIDDEN` |
| `test` | `HIDDEN` | `HIDDEN` |

因此：

- 之前任何直接在官方 `dev` 上计算出的 OpenQA 指标，都只能视为流程联调结果。
- 真实实验必须使用 `train -> holdout` 固定划分。

---

## 4. 真实 Holdout 划分

固定划分规则：

- 随机种子：`42`
- 验证比例：`0.2`
- 语言分层抽样

### 4.1 visual_openqa

| Split | 样本数 |
| :--- | ---: |
| train | 423 |
| holdout | 105 |

目录：

- `data/splits/visual_openqa/seed42_val0.2/train.parquet`
- `data/splits/visual_openqa/seed42_val0.2/holdout.parquet`
- `data/splits/visual_openqa/seed42_val0.2/manifest.json`

### 4.2 textual_openqa

| Split | 样本数 |
| :--- | ---: |
| train | 240 |
| holdout | 60 |

目录：

- `data/splits/textual_openqa/seed42_val0.2/train.parquet`
- `data/splits/textual_openqa/seed42_val0.2/holdout.parquet`
- `data/splits/textual_openqa/seed42_val0.2/manifest.json`

---

## 5. 实验配置

统一基座模型：

| 字段 | 值 |
| :--- | :--- |
| Base model | `Qwen/Qwen2.5-VL-3B-Instruct` |
| GPU | `RTX 3090 24GB` |
| 推理 dtype | `float16` |
| 推理模式 | `local_files_only` |
| HF 镜像 | `https://hf-mirror.com` |
| COMET | `COMET_LOCAL_FILES_ONLY=1` |

OpenQA 推理像素上限：

| Task | `max_pixels` |
| :--- | ---: |
| `textual_openqa` | `501760` |
| `visual_openqa` | `200704` |

QLoRA 配置：

| 字段 | 值 |
| :--- | :--- |
| 量化 | 4-bit NF4 |
| LoRA rank | `r=16` |
| LoRA alpha | `32` |
| LoRA dropout | `0.05` |
| target modules | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` |
| epochs | `2` |
| learning rate | `2e-4` |
| batch size | `1` |
| grad accumulation | `8` |
| warmup ratio | `0.03` |

可训练参数：

- 总参数：`2,071,177,216`
- 可训练参数：`37,152,768`
- 可训练占比约：`1.79%`

这属于参数高效微调，不是全量微调。

---

## 6. OpenQA 对比实验结果

### 6.1 textual_openqa holdout

| 方案 | BLEU Avg | ROUGE-L | METEOR | COMET |
| :--- | ---: | ---: | ---: | ---: |
| baseline | 0.0796 | 0.1265 | 0.1102 | 0.6356 |
| prompt_fix_v1 | 0.0723 | 0.1044 | 0.0867 | 0.6341 |
| prompt_fix_v1 + QLoRA | 0.1364 | 0.1962 | 0.1126 | 0.6127 |

结果目录：

- baseline: `submissions/textual_openqa/20260423_163223_holdout_baseline_textual_qwen25vl3b_fp16_p501760/`
- prompt_fix: `submissions/textual_openqa/20260423_181200_holdout_promptfix_textual_qwen25vl3b_fp16_p501760/`
- prompt+QLoRA: `submissions/textual_openqa/20260423_192700_holdout_promptfix_textual_qwen25vl3b_qlora_r16_e2_p501760/`

结论：

- `prompt_fix_v1` 单独使用是负收益。
- `QLoRA` 明显提升了字符串重合类指标：`BLEU/ROUGE/METEOR`。
- `COMET` 从 `0.6356` 降到 `0.6127`，说明模型更贴近参考答案表面形式，但语义泛化未同步提升。

### 6.2 visual_openqa holdout

| 方案 | BLEU Avg | ROUGE-L | METEOR | COMET |
| :--- | ---: | ---: | ---: | ---: |
| baseline | 0.0645 | 0.1143 | 0.0979 | 0.5870 |
| prompt_fix_v1 | 0.0684 | 0.1085 | 0.0872 | 0.5561 |
| prompt_fix_v1 + shared QLoRA | 0.1140 | 0.1502 | 0.1165 | 0.6100 |

结果目录：

- baseline: `submissions/visual_openqa/20260423_163512_holdout_baseline_visual_qwen25vl3b_fp16_p200704/`
- prompt_fix: `submissions/visual_openqa/20260423_193000_holdout_promptfix_visual_qwen25vl3b_fp16_p200704/`
- shared QLoRA eval: `submissions/visual_openqa/20260423_205500_holdout_crossqlora_visual_from_textual_qwen25vl3b_r16_e2/`

说明：

- `visual_openqa` 这里的第三组不是 task-specific visual QLoRA，而是复用 `textual_openqa` 上训练好的 OpenQA adapter。
- 在当前 holdout 上，这个共享 adapter 反而优于 visual baseline 和 prompt_fix。

---

## 7. 微调训练记录

### 7.1 textual_openqa QLoRA

训练目录：

- `outputs/textual_openqa/20260423_183500_holdout_promptfix_textual_qwen25vl3b_qlora_r16_e2_p501760/`

训练摘要：

| 字段 | 值 |
| :--- | :--- |
| train samples | 240 |
| epochs | 2 |
| max_pixels | 501760 |
| final train_loss | 1.4272 |
| adapter 输出 | `outputs/textual_openqa/20260423_183500_holdout_promptfix_textual_qwen25vl3b_qlora_r16_e2_p501760/adapter` |

从终端日志可见，loss 从约 `2.16` 下降到了约 `1.05`，最终平均 `train_loss=1.4272`。

### 7.2 visual_openqa QLoRA

任务级训练状态：

| 方案 | 结果 |
| :--- | :--- |
| task-specific visual QLoRA, `max_pixels=200704` | OOM，无法启动首个 batch |
| sanity visual QLoRA, `max_pixels=100352`, 2 样本 | 可运行，但速度过慢，不适合完整训练 |
| shared textual OpenQA adapter -> visual holdout | 可运行，且 holdout 指标最佳 |

sanity 训练目录：

- `outputs/visual_openqa/20260423_204000_sanity_visual2_promptfix_qlora_p100352/`

sanity 训练摘要：

| 字段 | 值 |
| :--- | :--- |
| train samples | 2 |
| epochs | 1 |
| max_pixels | 100352 |
| final train_loss | 2.3715 |

残余风险：

- 当前硬件下无法完成 task-specific visual QLoRA 的全量训练。
- 因此最终 `visual_openqa` 提交文件采用了“共享 adapter”折中方案。

---

## 8. 当前四份建议提交文件

### 8.1 MCQ

- `submissions/visual_mcq/20260423_105810_qwen25vl3b_baseline_v2fix/submission.json`
- `submissions/textual_mcq/20260423_105810_qwen25vl3b_baseline_v2fix/submission.json`

当前分布检查：

| Task | 分布 |
| :--- | :--- |
| `visual_mcq` | `B:446, C:363, D:264, A:44` |
| `textual_mcq` | `B:812, C:391, D:318, A:132` |

说明：

- 已确认不再退化成“全 A”或“全 B”。

### 8.2 OpenQA

- `submissions/visual_openqa/20260423_212200_final_visual_openqa_promptfix_sharedqlora_r16_e2_p200704/submission.json`
- `submissions/textual_openqa/20260423_210500_final_textual_openqa_promptfix_qlora_r16_e2_p501760/submission.json`

格式校验：

| Task | 样本数 | 校验结果 |
| :--- | ---: | :--- |
| `visual_openqa` | 439 | valid |
| `textual_openqa` | 424 | valid |

---

## 9. 已确认无效或仅供参考的结果

| 目录/类型 | 状态 | 原因 |
| :--- | :--- | :--- |
| `*_dev_eval_*` | 仅流程联调 | `dev` 标注为 `HIDDEN` |
| `qwen25vl3b_baseline_v1` | 历史无效 | 旧版提取逻辑问题 |
| 远端 `Qwen3-VL-32B-Instruct` API | 不用于正式结果 | 图像理解链路不稳定 |
| visual task-specific QLoRA full run | 未完成 | 当前 3090 环境 OOM |

---

## 10. 后续建议

如果继续提分，优先顺序建议如下：

1. 修正多语言 OCR 和答案标准化，而不是继续堆 prompt。
2. 为 `visual_openqa` 单独做更轻量的数据裁剪或更低分辨率训练。
3. 如果更换到更大显存设备，再尝试真正的 visual task-specific QLoRA。
4. 若官方后续开放带 gold 的 dev/test，再重新核实 COMET 是否与当前 holdout 结论一致。
