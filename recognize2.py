"""
新一代识别管线：LineDetector v2 粗定位 → CTC 置信度精修 → CRNN-CTC 整行识别
用法:
    from recognize2 import recognize
    result = recognize(img_bgr)  # {'text', 'confidence', 'box', 'candidates'}
"""
import os, cv2, numpy as np
import torch
import torch.nn as nn

PROJ = os.path.dirname(os.path.abspath(__file__))

from crnn import CRNN, recognize_strip, recognize_strip_constrained, norm_twin
from refine import refine_line_box, ctc_score
from pipeline import preprocess, LineDetector as LD  # 复用预处理与检测器架构

_device = 'cuda' if torch.cuda.is_available() else 'cpu'
_det = None
_rec = None

def load_models():
    global _det, _rec
    if _det is None:
        _det = LD().to(_device)
        path = os.path.join(PROJ, 'line_detector2.pth')
        if not os.path.exists(path):
            path = os.path.join(PROJ, 'line_detector.pth')
        _det.load_state_dict(torch.load(path, map_location=_device))
        _det.eval()
    if _rec is None:
        _rec = CRNN().to(_device)
        _rec.load_state_dict(torch.load(os.path.join(PROJ, 'crnn.pth'), map_location=_device))
        _rec.eval()

@torch.no_grad()
def detect_box(enhanced):
    """LineDetector → (x1,y1,x2,y2)"""
    h, w = enhanced.shape
    im = cv2.resize(enhanced, (640, 640)).astype(np.float32) / 127.5 - 1.0
    t = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).to(_device)
    cx, cy, bw, bh = _det(t).cpu().numpy()[0]
    bw *= 1.15   # 宽度余量
    x1 = int(max(0, (cx - bw/2) * w)); x2 = int(min(w, (cx + bw/2) * w))
    y1 = int(max(0, (cy - bh/2) * h)); y2 = int(min(h, (cy + bh/2) * h))
    return x1, y1, x2, y2

def recognize(img_bgr, do_refine=True, do_constrain=True):
    load_models()
    enhanced = preprocess(img_bgr)
    box = detect_box(enhanced)
    if do_refine:
        text, score, rbox, cands = refine_line_box(_rec, enhanced, box, _device)
        box = rbox
    else:
        x1, y1, x2, y2 = box
        strip = enhanced[y1:y2, x1:x2]
        text, score = ctc_score(_rec, strip, _device)
        cands = []
    text = norm_twin(text)   # O→D、R→C（喷码字体不可分）
    cands = [(s, norm_twin(t), b) if isinstance(t, str) else (s, t, b)
             for s, t, b in cands]
    # 格式约束解码：最终输出必为 DDDDDDDDLLLDDDD-DD 形态
    # （8 位日期 + 3 字母 + 4 数字 + -28），模糊帧由格式先验兜底。
    # 注意：置信度沿用贪心评分（含点阵度因子，0.55 阈值已校准）；
    # 束搜索路径概率与对错相关性弱（实测正确/错误串分布重叠大），仅作参考。
    out_text = text
    cconf, ccands = None, []
    if do_constrain:
        x1, y1, x2, y2 = box
        strip = enhanced[y1:y2, x1:x2]
        ctext, cconf, ccands = recognize_strip_constrained(_rec, strip, _device)
        if ctext:
            out_text = ctext
    return {
        'text': out_text,
        'text_raw': text,          # 贪心解码原文（诊断用）
        'confidence': round(min(score, 1.0), 3),
        'constrained_conf': cconf,  # 束搜索路径概率（弱参考）
        'box': list(box),
        'candidates': cands,
        'constrained_candidates': ccands,
        'warning': '识别置信度偏低，建议人工复检' if score < 0.55 else None,
    }

if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'bottle/bottle_1.jpg'
    img = cv2.imread(path)
    r = recognize(img)
    print(f"识别: {r['text']}  置信度: {r['confidence']}")
    if r['warning']: print('警告:', r['warning'])
