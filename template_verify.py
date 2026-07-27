"""
像素字库验证器：候选串 → 模板渲染 → 与真实条带比对（render-and-compare）
利用手绘像素模板（含短横线等结构特征）对束搜索候选做二次裁决。
比对用单向倒角距离（渲染点应落在真实点阵上），对轻微错位鲁棒。
"""
import os
import cv2
import numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(PROJ, 'templates')

_tpl_cache = {}

def _load_templates():
    """加载 templates/*.png → {char: 32×32 点阵掩膜(0/1，点为1)}"""
    global _tpl_cache
    if _tpl_cache:
        return _tpl_cache
    tpl = {}
    for fn in os.listdir(TEMPLATE_DIR):
        name, ext = os.path.splitext(fn)
        if ext.lower() != '.png' or len(name) != 1:
            continue
        img = cv2.imread(os.path.join(TEMPLATE_DIR, fn), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        tpl[name] = (img < 128).astype(np.uint8)
    _tpl_cache = tpl
    return tpl

def render_string(text, cell=32, gap_ratio=0.28):
    """候选串 → 渲染条带（0/1 掩膜）。缺模板的字符留空白格保持对齐。"""
    tpl = _load_templates()
    gap = int(cell * gap_ratio)
    cells = []
    for ch in text:
        t = tpl.get(ch)
        if t is None:
            t = np.zeros((cell, cell), np.uint8)   # 无模板（D/O/R 未画）：空位
        cells.append(t)
        cells.append(np.zeros((cell, gap), np.uint8))
    cells.pop()   # 去掉末尾 gap
    return np.concatenate(cells, axis=1)

def _dot_mask(strip_gray):
    """真实条带 → 点阵掩膜：自适应二值化 + 面积过滤（与 refine.dotness 同思路）"""
    if strip_gray.size == 0:
        return None
    h, w = strip_gray.shape
    s = strip_gray
    if w > 400:
        s = cv2.resize(strip_gray, (400, max(8, int(h * 400 / w))))
    binary = cv2.adaptiveThreshold(s, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
    if n <= 1:
        return None
    mask = np.zeros_like(binary)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where((areas >= 3) & (areas <= 150))[0] + 1
    mask[np.isin(labels, keep)] = 1
    return mask

def template_match_score(text, strip_gray):
    """候选串与真实条带的匹配度（0~1，越高越好）。
    单向倒角：渲染点到真实点阵的平均距离 → exp(-d/1.5) 映射到 0~1。"""
    mask = _dot_mask(strip_gray)
    if mask is None:
        return 0.0
    rend = render_string(text)
    rend = cv2.resize(rend, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(rend)
    if len(ys) == 0:
        return 0.0
    # 距离变换：到最近真实点的距离
    dt = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 3)
    d = dt[ys, xs].mean()
    return float(np.exp(-d / 1.5))

def rerank_with_template(cands, strip_gray, tpl_weight=3.0, topk=3):
    """对束搜索候选重排：总分 = CTC 对数概率 + tpl_weight × 模板匹配分。
    cands: [(text, logprob), ...]（logprob 为总长 18 的累计对数概率，多为负数）
    返回 [(text, total_score, tpl_score), ...] 按总分降序。"""
    out = []
    for text, lp in cands:
        ts = template_match_score(text, strip_gray)
        out.append((text, lp + tpl_weight * ts, ts))
    out.sort(key=lambda x: -x[1])
    return out[:topk]

if __name__ == '__main__':
    import sys
    sys.path.insert(0, PROJ)
    import json
    import pipeline as P
    from crnn import CHARSET

    # 自检：bottle_42 的三个候选（正确的是 0606）
    base = 'bottle_42'
    img = cv2.imread(f'bottle/{base}.jpg')
    enhanced = P.preprocess(img)
    data = json.load(open(f'annotations/{base}_enhanced.json', encoding='utf-8'))
    boxes = sorted([b for b in data['boxes'] if b.get('label') in CHARSET], key=lambda b: b['x'])
    gx1 = min(b['x'] for b in boxes); gx2 = max(b['x2'] for b in boxes)
    gy1 = min(b['y'] for b in boxes); gy2 = max(b['y2'] for b in boxes)
    h, w = enhanced.shape
    lh, lw = gy2 - gy1, gx2 - gx1
    strip = enhanced[max(0, int(gy1 - 0.4*lh)):min(h, int(gy2 + 0.4*lh)),
                     max(0, int(gx1 - 0.03*lw)):min(w, int(gx2 + 0.03*lw))]
    cands = [('20250811CCA0606-28', -3.2),   # 正确
             ('20250811CCA0660-28', -3.6),
             ('20250811CCA0006-28', -4.1)]
    print('候选重排（正确串应排第一）:')
    for text, total, ts in rerank_with_template(cands, strip):
        print(f'  {text}  total={total:.2f}  tpl={ts:.3f}')
