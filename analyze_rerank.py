"""
离线分析 candidate_dump.json：
1) GT 在 top-K 候选中的命中率（重排增益上限）
2) 日期/-28 先验 vs 模板重排 vs 组合 的整串全对数
"""
import os, sys, json
import cv2, numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

import pipeline as P
from crnn import CHARSET, _valid_date
from template_verify import template_match_score

def build_strip(base, kind):
    img = cv2.imread(os.path.join(kind, base + '.jpg'))
    with open(f'annotations/{base}_enhanced.json', encoding='utf-8') as f:
        data = json.load(f)
    boxes = sorted([b for b in data['boxes'] if b.get('label') in CHARSET], key=lambda b: b['x'])
    gx1 = min(b['x'] for b in boxes); gx2 = max(b['x2'] for b in boxes)
    gy1 = min(b['y'] for b in boxes); gy2 = max(b['y2'] for b in boxes)
    enhanced = P.preprocess(img)
    h, w = enhanced.shape
    lh, lw = gy2 - gy1, gx2 - gx1
    return enhanced[max(0, int(gy1 - 0.4*lh)):min(h, int(gy2 + 0.4*lh)),
                    max(0, int(gx1 - 0.03*lw)):min(w, int(gx2 + 0.03*lw))]

def prior_adj(text):
    a = 0.0
    if _valid_date(text): a += 0.8
    if text.endswith('28'): a += 0.5
    return a

def main():
    rows = json.load(open('candidate_dump.json', encoding='utf-8'))
    n = len(rows)

    # 1) GT 命中率@K
    print('=== GT 在 top-K 候选中的命中率 ===')
    for K in (1, 2, 3, 5, 8):
        hit = sum(any(t == r['gt'] for t, _ in r['cands'][:K]) for r in rows)
        print(f'  K={K}: {hit}/{n} ({hit/n*100:.1f}%)')

    # 2) 各重排策略的整串全对数
    strips = {}
    def get_strip(r):
        if r['base'] not in strips:
            strips[r['base']] = build_strip(r['base'], r['kind'])
        return strips[r['base']]

    def count(pick):
        return sum(pick(r) == r['gt'] for r in rows)

    base_raw   = count(lambda r: max(r['cands'], key=lambda c: c[1])[0])
    base_prior = count(lambda r: max(r['cands'], key=lambda c: c[1] + prior_adj(c[0]))[0])
    print(f'\n=== 整串全对（{n} 张）===')
    print(f'  仅 CTC 概率        : {base_raw}')
    print(f'  CTC + 日期/28 先验 : {base_prior}')

    print('  CTC + 先验 + 模板重排（不同权重）:')
    for w in (0.5, 1.0, 2.0, 3.0, 5.0):
        def pick(r, w=w):
            strip = get_strip(r)
            return max(r['cands'],
                       key=lambda c: c[1] + prior_adj(c[0]) + w * template_match_score(c[0], strip))[0]
        print(f'    w={w}: {count(pick)}')

    # 3) 先验重排后仍错、但 GT 在候选里的样本（模板重排的潜在收益空间）
    print('\n=== 先验重排仍错但 GT 在 top-8 的样本 ===')
    for r in rows:
        best = max(r['cands'], key=lambda c: c[1] + prior_adj(c[0]))[0]
        if best != r['gt'] and any(t == r['gt'] for t, _ in r['cands']):
            rank = [t for t, _ in r['cands']].index(r['gt']) + 1
            print(f"  {r['base']:<12} GT: {r['gt']}  (rank {rank})  当前: {best}")

if __name__ == '__main__':
    main()
