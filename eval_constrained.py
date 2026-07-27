"""
格式约束解码评估：C2（完美框）与 R（精修框）两条路径
对比 贪心解码 vs 模板约束束搜索 的字符准确率与整串全对数
"""
import os, sys, json, glob
import cv2, numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

import torch
import pipeline as P
from crnn import CRNN, recognize_strip, recognize_strip_constrained, CHARSET, norm_twin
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
    model_path = sys.argv[1] if len(sys.argv) > 1 else 'crnn.pth'
    print(f'评估模型: {model_path}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CRNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    P.load_models()

    rows = []
    files = sorted(glob.glob('annotations/*_enhanced.json'))
    for i, fp in enumerate(files):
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

        # C2: 完美框
        cy1 = max(0, int(gy1 - 0.4*lh)); cy2 = min(h, int(gy2 + 0.4*lh))
        cx1 = max(0, int(gx1 - 0.03*lw)); cx2 = min(w, int(gx2 + 0.03*lw))
        strip_c2 = enhanced[cy1:cy2, cx1:cx2]
        pred_c2 = norm_twin(recognize_strip(model, strip_c2, device))
        pred_c2k, conf_c2k, _ = recognize_strip_constrained(model, strip_c2, device)

        # R: 检测 + 精修框（框的选择沿用贪心评分，最终解码分别比较）
        # 注：R2（约束评分选框）已证实更差（印刷区也能出高概率合法串），不再评估
        y1, y2, x1, x2, _, _ = P.find_code_line(enhanced)
        pred_r, score_r, box_r, _ = refine_line_box(model, enhanced, (x1, y1, x2, y2), device)
        pred_r = norm_twin(pred_r)
        rx1, ry1, rx2, ry2 = box_r
        strip_r = enhanced[ry1:ry2, rx1:rx2]
        pred_rk, conf_rk, _ = recognize_strip_constrained(model, strip_r, device)

        rows.append(dict(base=base, kind=kind, gt=gt,
                         c2=pred_c2, c2k=pred_c2k, r=pred_r, rk=pred_rk,
                         c2_acc=char_acc(pred_c2, gt),
                         c2k_acc=char_acc(pred_c2k, gt),
                         r_acc=char_acc(pred_r, gt),
                         rk_acc=char_acc(pred_rk, gt)))
        print(f'[{i+1}/{len(files)}] {base}  C2k={pred_c2k}  Rk={pred_rk}', flush=True)

    def report(subset, name):
        n = len(subset)
        if not n: return
        c2  = np.mean([r['c2_acc'] for r in subset])
        c2k = np.mean([r['c2k_acc'] for r in subset])
        ra  = np.mean([r['r_acc'] for r in subset])
        rk  = np.mean([r['rk_acc'] for r in subset])
        e_c2  = sum(r['c2'] == r['gt'] for r in subset)
        e_c2k = sum(r['c2k'] == r['gt'] for r in subset)
        e_r   = sum(r['r'] == r['gt'] for r in subset)
        e_rk  = sum(r['rk'] == r['gt'] for r in subset)
        print(f'\n=== {name} ({n} 张) ===')
        print(f'  C2 完美框 : 贪心 {c2*100:.1f}% (整串 {e_c2}/{n})  →  约束 {c2k*100:.1f}% (整串 {e_c2k}/{n})')
        print(f'  R 精修框  : 贪心 {ra*100:.1f}% (整串 {e_r}/{n})  →  约束 {rk*100:.1f}% (整串 {e_rk}/{n})')

    report([r for r in rows if r['kind'] == 'bottle'], '瓶体')
    report([r for r in rows if r['kind'] == 'can'], '罐体')
    report(rows, '全部')

    # 约束解码后仍错的样本（用于下一步攻坚）
    print('\n=== 约束解码仍错的样本 ===')
    for r in rows:
        if r['rk'] != r['gt']:
            print(f"  {r['base']:<12} GT: {r['gt']}")
            print(f"  {'':<12} 贪心: {r['r']}  约束: {r['rk']}")

    with open('eval_constrained_results.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f'\n明细已保存: eval_constrained_results.json ({len(rows)} 条)')

if __name__ == '__main__':
    main()
