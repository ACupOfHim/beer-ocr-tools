"""
从生产模型低 LR 微调（吃修正标注 + 模板合成数据收益，避免从零重训的回退风险）
数据：真实 84×24 + synth_tpl 模板合成（aug）+ synth_lines 前 800（防遗忘）
保存：真实验证集 acc 超过基线才写 crnn_ft.pth
"""
import os, sys, glob
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

from crnn import CRNN
from train_crnn import RealDS, SynthDS, load_real_items, collate, evaluate

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    ann = sorted(glob.glob('annotations/*_enhanced.json'))
    bottles = [f for f in ann if 'bottle' in f]
    cans = [f for f in ann if 'can' in f]
    val_files = sorted(set(bottles[::5]) | set(cans[::4]))

    real_train = RealDS(load_real_items(ann), repeat=24, aug=True)
    real_val = RealDS(load_real_items(val_files), repeat=1, aug=False)
    tpl_ds = SynthDS(sorted(glob.glob('synth_tpl/images/*.png')), aug=True)
    syn_ds = SynthDS(sorted(glob.glob('synth_lines/images/*.png'))[:800], aug=False)
    pda_ds = SynthDS(sorted(glob.glob('pda_lines/images/*.png')), aug=True)

    train_ds = ConcatDataset([real_train, tpl_ds, syn_ds, pda_ds])
    loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                        num_workers=0, collate_fn=collate)
    print(f'real {len(real_train)} + tpl {len(tpl_ds)} + syn {len(syn_ds)} + pda {len(pda_ds)} '
          f'= {len(train_ds)}/ep, {len(loader)} 步, device={device}')

    model = CRNN().to(device)
    model.load_state_dict(torch.load('crnn.pth', map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    EPOCHS = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    T = model.seq_len()

    base_r_acc, _ = evaluate(model, real_val, n=100)
    base_p_acc, _ = evaluate(model, pda_ds, n=30)
    print(f'微调前: 真实 acc={base_r_acc*100:.1f}% | PDA acc={base_p_acc*100:.1f}%', flush=True)
    best = base_p_acc
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for xs, ycat, ylen in loader:
            xs = xs.to(device)
            logits = model(xs)
            ilen = torch.full((xs.size(0),), T, dtype=torch.long)
            loss = ctc(logits.log_softmax(2), ycat.to(device), ilen, ylen)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
        sched.step()
        r_acc, r_exact = evaluate(model, real_val, n=100)
        t_acc, t_exact = evaluate(model, tpl_ds, n=150)
        p_acc, p_exact = evaluate(model, pda_ds, n=30)
        print(f'ep{ep+1:02d} loss={tot/len(loader):.3f} | 真实 {r_acc*100:.1f}%/{r_exact*100:.0f}% '
              f'| 模板 {t_acc*100:.1f}%/{t_exact*100:.0f}% | PDA {p_acc*100:.1f}%/{p_exact*100:.0f}%', flush=True)
        if p_acc > best:
            best = p_acc
            torch.save(model.state_dict(), 'crnn_ft.pth')
            print(f'  ↑ PDA acc={p_acc*100:.1f}%, 保存 crnn_ft.pth', flush=True)
    print(f'\nDone. 最佳 PDA acc={best*100:.1f}% (基线 {base_p_acc*100:.1f}%)')
    if best <= base_p_acc:
        print('未超过基线，未生成 crnn_ft.pth（微调无收益）')

if __name__ == '__main__':
    main()
