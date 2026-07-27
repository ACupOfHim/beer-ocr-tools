"""
导出 C2 完美框条带的束搜索 top-8 原始候选 → candidate_dump.json
供离线分析：GT 命中率@K、模板重排增益（无需重复跑模型）
"""
import os, sys, json, glob
import cv2, numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

import torch
import pipeline as P
from crnn import (CRNN, CHARSET, strip_to_tensor, constrained_beam_search)

def main():
    device = 'cpu'
    model = CRNN().to(device)
    model.load_state_dict(torch.load('crnn.pth', map_location=device))
    model.eval()

    rows = []
    files = sorted(glob.glob('annotations/*_enhanced.json'))
    for i, fp in enumerate(files):
        base = os.path.basename(fp).replace('_enhanced.json', '')
        kind = 'bottle' if 'bottle' in base else 'can'
        img_path = os.path.join(kind, base + '.jpg')
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        with open(fp, encoding='utf-8') as f:
            data = json.load(f)
        boxes = [b for b in data.get('boxes', []) if b.get('label') in CHARSET]
        if not boxes:
            continue
        boxes.sort(key=lambda b: b['x'])
        gt = ''.join(b['label'] for b in boxes)
        gx1 = min(b['x'] for b in boxes); gx2 = max(b['x2'] for b in boxes)
        gy1 = min(b['y'] for b in boxes); gy2 = max(b['y2'] for b in boxes)

        enhanced = P.preprocess(img)
        h, w = enhanced.shape
        lh, lw = gy2 - gy1, gx2 - gx1
        cy1 = max(0, int(gy1 - 0.4*lh)); cy2 = min(h, int(gy2 + 0.4*lh))
        cx1 = max(0, int(gx1 - 0.03*lw)); cx2 = min(w, int(gx2 + 0.03*lw))
        strip = enhanced[cy1:cy2, cx1:cx2]

        t = strip_to_tensor(strip).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(t)[:, 0, :]
        logp = torch.log_softmax(logits, dim=1).cpu().numpy().astype(np.float64)
        cands = constrained_beam_search(logp, beam_width=10)[:8]
        rows.append(dict(base=base, kind=kind, gt=gt,
                         cands=[[t_, lp] for t_, lp in cands]))
        print(f'[{i+1}/{len(files)}] {base} top1={cands[0][0] if cands else ""}', flush=True)

    with open('candidate_dump.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f'已保存 candidate_dump.json ({len(rows)} 条)')

if __name__ == '__main__':
    main()
