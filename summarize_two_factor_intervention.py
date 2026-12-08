# -*- coding: utf-8 -*-
"""Generate the compact intervention table and mechanism figure from fixed records."""
from run_two_factor_intervention import ROOT, PROTOCOLS, make_images
from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from paper_figure_style import PALETTE, apply_style

PROJECT = Path(__file__).resolve().parents[1]


def main():
    verification = json.loads((ROOT/'verification.json').read_text(encoding='utf-8'))
    assert verification['status'] == 'PASS'
    entries = [
        ('完整因子交叉', '128/8', verification['batches'][0]['counts'], '异质幅度与共享纹理'),
        ('全异原图测试', '128/128', verification['batches'][1]['counts'], '冻结参数与原图隔离'),
    ]
    names = [('统一视图对比度', '幅度轮廓共享'), ('移除背景纹理', '竞争强度归零'),
             ('打散背景对应', '竞争支持失配'), ('逐像素z-score', '改变特征加权')]
    entries.extend((label, '128/8', row['counts'], effect)
                   for (label, effect), row in zip(names, verification['ablations']))
    table = [r'\begin{table}[htbp]\centering\footnotesize',
        r'\caption{真实像素的受控双因子干预，每行100个匹配任务。$N$为单视图精确共识数；宏观阈值为$d_{\rm pair}\ge30\%$，严格反转另要求三个两端联盟保持共同划分。后两计数以$N$为分母。原图数与渲染对象数分别列示。}\label{tab:two-factor-intervention}',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{lrrrrl}\toprule',
        r'设计／消融 & 对象／原图 & $N/100$ & 宏观反转／$N$ & 严格反转／$N$ & 机制条件\\\midrule']
    for label, size, row, effect in entries:
        n = row['local_consensus']
        table.append('%s & %s & %d/100 & %d/%d & %d/%d & %s\\\\' %
                     (label, size, n, row['single_exact_macro'], n, row['strict_macro'], n, effect))
    table.append(r'\bottomrule\end{tabular}\end{table}')
    (ROOT/'main_table.tex').write_text('\n'.join(table)+'\n', encoding='utf-8')

    apply_style()
    BLUE = PALETTE['blue']
    VERMILION = PALETTE['vermilion']
    SLATE = PALETTE['slate']
    GRAY = PALETTE['gray']
    GUIDE = PALETTE['guide']

    t_cross = float(verification['tensor_checks']['crossing_parameter'])
    eta_val = 113.0 / 120.0

    fig = plt.figure(figsize=(10.5, 3.35))
    grid = fig.add_gridspec(1, 3, width_ratios=(0.96, 1.12, 1.14),
                            left=0.05, right=0.98, top=0.83, bottom=0.17, wspace=0.28)

    # (a) Three-view pixel renderings
    pixels = grid[0, 0].subgridspec(3, 4, hspace=0.14, wspace=0.10)
    images, _, digit, background, _ = make_images(PROTOCOLS[0], 2026111700)
    for i in range(3):
        for j, index in enumerate((6, 7, 70, 71)):
            ax = fig.add_subplot(pixels[i, j])
            ax.imshow(images[i, index], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title('%d / %s' % (digit[index], '+' if background[index] else '$-$'),
                             fontsize=8.3, pad=3)
            if j == 0:
                ax.set_ylabel('View %d' % (i + 1), fontsize=8.3)
    fig.text(0.172, 0.945, '(a) Three-view pixel renderings',
             ha='center', va='top', fontsize=9.6)

    # (b) Full factorial: exact crossing (R = 0)
    ax = fig.add_subplot(grid[0, 1])
    gram = 0.1 * np.eye(3) + 0.9 * np.ones((3, 3))
    t = np.linspace(0, 1, 301)
    support = []
    for point in t:
        w = np.array([0.5 - point / 6.0, 0.5 - point / 6.0, point / 3.0])
        support.append(np.linalg.eigvalsh(np.sqrt(w)[:, None] * gram * np.sqrt(w)[None, :])[-1])
    support = np.array(support)

    ax.axvspan(t_cross, 1.0, color='#F3F4F6', alpha=0.85, zorder=0)
    ax.plot(t, support, color=BLUE, lw=1.8, label='Digit shape branch')
    ax.axhline(eta_val, color=VERMILION, lw=1.8, ls='--', label='Shared border texture')
    ax.axvline(t_cross, color=GUIDE, ls=':', lw=1.0)
    ax.scatter([t_cross], [eta_val], color=VERMILION, s=26, zorder=5)

    ax.text(t_cross * 0.48, 0.9345, 'Partition A\n(digit)', ha='center', va='bottom',
            fontsize=8.0, color=BLUE)
    ax.text(t_cross + (1.0 - t_cross) * 0.56, 0.9442, 'Partition B\n(border)', ha='center', va='bottom',
            fontsize=8.0, color=VERMILION)
    ax.annotate('Exact crossing\n(gap = 0)', xy=(t_cross + 0.01, eta_val - 0.0002),
                xytext=(0.56, 0.9383), fontsize=7.8, color='#374151', ha='left', va='center',
                arrowprops=dict(arrowstyle='->', color=GRAY, lw=0.85))

    ax.set_xlim(0, 1)
    ax.set_ylim(0.933, 0.953)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(['0\n(2-view)', '0.5', '1\n(3-view)'])
    ax.set_title(r'(b) Full factorial: exact crossing ($R=0$)', fontsize=9.6, pad=12)
    ax.set_xlabel(r'Fusion path $t$')
    ax.set_ylabel('Relative branch support')
    ax.legend(loc='upper right', frameon=False)
    ax.grid(axis='y')

    # (c) Disjoint images: positive-gap rotation (R != 0)
    ax = fig.add_subplot(grid[0, 2])
    _, ss, _, _, _ = make_images(PROTOCOLS[1], 2026111705)
    styles = [
        ((0, 1), BLUE, '-', 'Face {1,2}'),
        ((0, 2), SLATE, '--', 'Face {1,3}'),
        ((1, 2), GRAY, '-.', 'Face {2,3}'),
    ]
    min_gap = 1e9
    for face, color, ls, label in styles:
        start = ss[list(face)].mean(0)
        end = ss.mean(0)
        gaps = []
        for point in t:
            values = eigh((1.0 - point) * start + point * end, eigvals_only=True,
                          subset_by_index=(125, 127), check_finite=False)
            gaps.append((values[1] - values[0]) * 100.0)
        gaps = np.array(gaps)
        min_gap = min(min_gap, float(gaps.min()))
        ax.plot(t, gaps, color=color, ls=ls, lw=1.75, label=label)

    ax.axhline(0, color=VERMILION, ls=':', lw=1.0)
    ax.axhspan(0, min_gap, color='#F3F4F6', alpha=0.90, zorder=0)
    ax.annotate('', xy=(0.13, min_gap), xytext=(0.13, 0.0),
                arrowprops=dict(arrowstyle='<->', color=GRAY, lw=0.95))
    ax.text(0.17, min_gap * 0.48, 'Gap > 0 throughout\n(yet flips 64/128 obj.)',
            ha='left', va='center', fontsize=7.9, color='#374151')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.80)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(['0\n(2-view)', '0.5', '1\n(3-view)'])
    ax.set_title(r'(c) Disjoint images: positive gap ($R\neq 0$)', fontsize=9.6, pad=12)
    ax.set_xlabel(r'Fusion path $t$')
    ax.set_ylabel(r'Spectral gap $\lambda_2-\lambda_3$ ($\times 10^{-2}$)')
    ax.legend(loc='upper left', frameon=False)
    ax.grid(axis='y')

    target = PROJECT / 'figures' / 'two_factor_intervention'
    fig.savefig(target.with_suffix('.pdf'), bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    print('Wrote intervention table and restrained three-panel figure.')


if __name__ == '__main__':
    main()
