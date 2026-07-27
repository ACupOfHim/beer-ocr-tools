"""
CTC 管线评估：C2（完美定位框）与 D（端到端 LineDetector 框）
指标：字符准确率（1-CER）+ 整串完全正确率，纠偏前后各一套
"""
import os, sys, json, glob
import cv2, numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

import torch
import pipeline as P
from crnn import CRNN, recognize_strip, recognize_strip_tta, CHARSET
from refine import refine_line_box

def lev(a, b):
    m, n = len(a), len(b)
    if m == 0: return n
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (a[i-1] != b[j-1]))
        prev = cur
    return prev[n]

def char_acc(pred, gt):
    L = max(len(pred), len(gt), 1)
    return 1 - lev(pred, gt) / L

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CRNN().to(device)
    model.load_state_dict(torch.load('crnn.pth', map_location=device))
    model.eval()
    P.load_models()

    rows = []
    for fp in sorted(glob.glob('annotations/*_enhanced.json')):
        base = os.path.basename(fp).replace('_enhanced.json', '')
        kind = 'bottle' if 'bottle' in base else 'can'
        img = cv2.imread(os.path.join(kind, base + '.jpg'))
        if img is None: continue
        prev_img = cv2.imread(f'preview/{base}_enhanced.png', cv2.IMREAD_GRAYSCALE)
        if prev_img is not None and img.shape[:2] != prev_img.shape[:2]:
            continue
        with open(fp, encoding='utf-8') as f: data = json.load(f)
        boxes = [b for b in data.get('boxes', []) if b.get('label') in CHARSET]
        if not boxes: continue
        boxes.sort(key=lambda b: b['x'])
        gt = ''.join(b['label'] for b in boxes)
        gx1 = min(b['x'] for b in boxes); gx2 = max(b['x2'] for b in boxes)
        gy1 = min(b['y'] for b in boxes); gy2 = max(b['y2'] for b in boxes)

        enhanced = P.preprocess(img)
        h, w = enhanced.shape
        lh = gy2 - gy1; lw = gx2 - gx1

        # C2: 完美框（含固定边距，与训练一致）
        cy1 = max(0, int(gy1 - 0.4*lh)); cy2 = min(h, int(gy2 + 0.4*lh))
        cx1 = max(0, int(gx1 - 0.03*lw)); cx2 = min(w, int(gx2 + 0.03*lw))
        pred_c2 = recognize_strip(model, enhanced[cy1:cy2, cx1:cx2], device)

        # D: 端到端（LineDetector 框）
        y1, y2, x1, x2, _, _ = P.find_code_line(enhanced)
        crop_d = enhanced[y1:y2, x1:x2]
        pred_d = recognize_strip(model, crop_d, device) if crop_d.size else ''

        # R: CTC 置信度精修框（单次解码；TTA 在此场景无增益）
        pred_r, score_r, box_r, _ = refine_line_box(model, enhanced, (x1, y1, x2, y2), device)

        rows.append(dict(base=base, kind=kind, gt=gt,
                         c2=pred_c2, d=pred_d, r=pred_r,
                         c2_acc=char_acc(pred_c2, gt),
                         d_acc=char_acc(pred_d, gt),
                         r_acc=char_acc(pred_r, gt),
                         c2c_acc=char_acc(P.correct_ocr(pred_c2), gt),
                         dc_acc=char_acc(P.correct_ocr(pred_d), gt),
                         rc_acc=char_acc(P.correct_ocr(pred_r), gt)))

    def report(subset, name):
        n = len(subset)
        if not n: return
        c2 = np.mean([r['c2_acc'] for r in subset])
        d = np.mean([r['d_acc'] for r in subset]); dc = np.mean([r['dc_acc'] for r in subset])
        ra = np.mean([r['r_acc'] for r in subset]); rc = np.mean([r['rc_acc'] for r in subset])
        e_c2 = sum(r['c2'] == r['gt'] for r in subset)
        e_d = sum(r['d'] == r['gt'] for r in subset)
        e_r = sum(r['r'] == r['gt'] for r in subset)
        print(f'\n=== {name} ({n} 张) ===')
        print(f'  C2 完美框 : 字符 {c2*100:.1f}% | 整串 {e_c2}/{n}')
        print(f'  D 端到端  : 字符 {d*100:.1f}% | 整串 {e_d}/{n}')
        print(f'  R 精修框  : 字符 {ra*100:.1f}% (纠偏 {rc*100:.1f}%) | 整串 {e_r}/{n}')

    report([r for r in rows if r['kind'] == 'bottle'], '瓶体')
    report([r for r in rows if r['kind'] == 'can'], '罐体')
    report(rows, '全部')

    print('\n=== 精修后最差 10 条 ===')
    rows.sort(key=lambda r: r['r_acc'])
    for r in rows[:10]:
        print(f"  {r['base']:<12} {r['r_acc']*100:4.0f}%")
        print(f"    GT  : {r['gt']}")
        print(f"    PRED: {r['r']}")

    with open('eval_ctc_results.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f'\n明细已保存: eval_ctc_results.json ({len(rows)} 条)')

if __name__ == '__main__':
    main()
