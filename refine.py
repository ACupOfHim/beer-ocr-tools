"""
CTC 置信度框精修：检测器粗框 → 邻域网格搜索 → 识别器置信度选优
评分 = 非 blank 平均 max-softmax × 点阵度(0.4~1.0) × 格式匹配(×1.5)
"""
import re
import cv2
import numpy as np
import torch
from crnn import decode, strip_to_tensor, BLANK, recognize_strip_constrained

FORMAT_RE = re.compile(r'^20\d{4,6}[A-Z]{2,3}\d{3,5}-\d{1,2}$')

def dotness(strip):
    """点阵程度：自适应二值化后点状连通域（面积 3~120）数量。
    点阵喷码有大量独立小点；印刷体是实心笔画（大连通域）。"""
    if strip.size == 0:
        return 0.0
    h, w = strip.shape
    s = strip
    if w > 400:
        s = cv2.resize(strip, (400, max(8, int(h * 400 / w))))
    binary = cv2.adaptiveThreshold(s, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    dots = ((areas >= 3) & (areas <= 120)).sum()
    return min(1.0, dots / 60.0)   # 60+ 点视为满分

@torch.no_grad()
def ctc_score(model, strip, device):
    """整行条带 → (解码字符串, 置信度)"""
    if strip.size == 0:
        return '', 0.0
    t = strip_to_tensor(strip).unsqueeze(0).to(device)
    logits = model(t)[:, 0, :]                     # (48, C)
    probs = torch.softmax(logits, dim=1)
    conf, ids = probs.max(dim=1)
    ids = ids.cpu().numpy(); conf = conf.cpu().numpy()
    text = decode(ids)
    nb = conf[ids != BLANK]
    score = float(nb.mean()) if len(nb) else 0.0
    score *= (0.4 + 0.6 * dotness(strip))
    # 长度先验：真码 16~18 字符，短解码（半行/残行）惩罚
    score *= min(1.0, max(0.3, len(text) / 18.0))
    if FORMAT_RE.match(text):
        score *= 1.5
    return text, score

@torch.no_grad()
def ctc_score_constrained(model, strip, device):
    """模板约束评分：约束解码置信度 × 点阵度。
    好框的条带会给出高概率的合法格式串，比贪心评分更直接命中真框。"""
    if strip.size == 0:
        return '', 0.0
    text, conf, _ = recognize_strip_constrained(model, strip, device)
    score = conf * (0.4 + 0.6 * dotness(strip))
    return text, score

def _search(model, enhanced, cx, cy, bw, bh, dys, sys_, sxs, device, score_fn=None):
    score_fn = score_fn or ctc_score
    h_img, w_img = enhanced.shape
    best = None
    for dy in dys:
        for sy in sys_:
            for sx in sxs:
                nbh, nbw = bh * sy, bw * sx
                ncy = cy + dy * bh
                ny1 = int(max(0, ncy - nbh / 2)); ny2 = int(min(h_img, ncy + nbh / 2))
                nx1 = int(max(0, cx - nbw / 2));  nx2 = int(min(w_img, cx + nbw / 2))
                if ny2 - ny1 < 10 or nx2 - nx1 < 30:
                    continue
                strip = enhanced[ny1:ny2, nx1:nx2]
                text, score = score_fn(model, strip, device)
                if best is None or score > best[0]:
                    best = (score, text, (nx1, ny1, nx2, ny2))
    return best

def refine_line_box(model, enhanced, box, device, verbose=False, score_fn=None):
    """两遍搜索：粗扫（大范围）→ 以最优为中心细扫。
    score_fn 可换用 ctc_score_constrained（模板约束评分）。
    返回 (text, score, best_box, candidates)"""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    # 第一遍：粗扫（大范围，防检测器大偏）
    b1 = _search(model, enhanced, cx, cy, bw, bh,
                 (-1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2),
                 (0.7, 1.0, 1.4), (0.85, 1.0, 1.15), device, score_fn)
    # 第二遍：以最优框为中心细扫
    bx1, by1, bx2, by2 = b1[2]
    bw2, bh2 = bx2 - bx1, by2 - by1
    b2 = _search(model, enhanced, (bx1+bx2)/2, (by1+by2)/2, bw2, bh2,
                 (-0.15, 0.0, 0.15), (0.9, 1.0, 1.1), (0.95, 1.0, 1.05), device, score_fn)
    best = b2 if b2[0] >= b1[0] else b1
    if verbose:
        print(f'    粗扫 {b1[0]:.3f}: {b1[1]}')
        print(f'    细扫 {b2[0]:.3f}: {b2[1]}')
    return best[1], best[0], best[2], [b1, b2]
