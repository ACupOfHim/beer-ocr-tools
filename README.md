# beer-ocr-tools

点阵喷码识别项目 — 评估与工具集

## 文件列表

### 推理管线

| 文件 | 说明 |
|------|------|
| recognize2.py | 新一代推理管线：LD 粗定位 → CTC 置信度精修 → CRNN-CTC 整行识别 |
| refine.py | CTC 置信度框精修算法：邻域网格搜索 + 评分函数 |
| finetune_crnn.py | CRNN 微调脚本（修正标注 + 合成数据增量训练） |
| eval_ctc.py | CTC 管线评估：完美框 vs 端到端 LD 框指标对比 |

### 格式约束与重排

| 文件 | 说明 |
|------|------|
| eval_constrained.py | 格式约束束搜索解码评估（贪心 vs 模板约束） |
| dump_candidates.py | 候选导出工具 |
| analyze_rerank.py | 候选重排分析 |
| template_verify.py | 模板验证工具 |

### 基础工具

| 文件 | 说明 |
|------|------|
| pixel_canvas.py | 像素画布工具（用于手绘字符模板） |

## 依赖

- Python 3.8+
- torch
- opencv-python
- numpy
