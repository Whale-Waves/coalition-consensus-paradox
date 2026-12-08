"""Vector diagrams for the existing eight-object mechanism and detection paths.

The mechanism uses the exact constants in the manuscript. The workflow records
the implemented information flow; no experimental measurements are generated.
"""
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as DrawingPath
import numpy as np

from paper_figure_style import PALETTE, apply_style

ROOT = Path(__file__).resolve().parents[1]
INK = '#29313B'
MUTED = '#657080'


def tint(color, amount):
    return tuple(1 - amount * (1 - x) for x in to_rgb(color))


def save(fig, name):
    for extension in ('pdf', 'png'):
        fig.savefig(ROOT/'figures'/(name+'.'+extension), dpi=300,
                    bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def gram_block(ax, matrix, color, labels):
    ax.set(xlim=(0, 3), ylim=(0, 3), aspect='equal')
    ax.axis('off')
    for i in range(3):
        for j in range(3):
            value = matrix[i, j]
            amount = .82 if value > .99 else .16
            ax.add_patch(Rectangle((j+.025, 2-i+.025), .95, .95,
                                   facecolor=tint(color, amount), edgecolor='none'))
            ax.text(j+.5, 2.5-i, labels[i][j], ha='center', va='center',
                    fontsize=12.5, color='white' if amount > .6 else color)


def make_mechanism():
    apply_style()
    blue, red = PALETTE['blue'], PALETTE['vermilion']
    costs = [Fraction(1, 12)*(1-Fraction(1, s)) for s in (1, 2, 3)]
    advantage = Fraction(1, 4)-Fraction(1, 5)
    assert costs == [Fraction(0), Fraction(1, 24), Fraction(1, 18)]
    assert costs[1] < advantage < costs[2]
    fig = plt.figure(figsize=(8.15, 3.25))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.15),
                           left=.015, right=.985, bottom=.20, top=.86, wspace=.36)
    left = fig.add_subplot(grid[0, 0])
    left.axis('off')
    left.set_title('(a) Direction alignment across views', loc='center', color=INK)
    for x, title, strength, color in [
            (.23, 'Reference branch', r'Local strength $1/4$', blue),
            (.77, 'Shared competitor', r'Local strength $1/5$', red)]:
        left.text(x, .95, title, ha='center', va='center', fontsize=9.5,
                  color=color, fontweight='semibold')
        left.text(x, .81, strength, ha='center', va='center', fontsize=9, color=INK)
    reference = np.full((3, 3), 2/3)
    np.fill_diagonal(reference, 1.)
    assert np.allclose(np.linalg.eigvalsh(reference), [1/3, 1/3, 7/3])
    gram_block(left.inset_axes([.035, .25, .39, .48]), reference, blue,
               [[r'$1$' if i == j else r'$2/3$' for j in range(3)] for i in range(3)])
    gram_block(left.inset_axes([.575, .25, .39, .48]), np.ones((3, 3)), red,
               [[r'$1$']*3 for _ in range(3)])
    left.text(.23, .17, r'$R_A=(a_i^{\top}a_j)$', ha='center', fontsize=10, color=INK)
    left.text(.77, .17, r'$R_B=\mathbf{1}\mathbf{1}^{\top}$', ha='center', fontsize=10, color=INK)
    left.text(.23, .015, r'$\kappa_A(s)>0\quad(s>1)$', ha='center', fontsize=9.5, color=blue)
    left.text(.77, .015, r'$\kappa_B(s)=0$', ha='center', fontsize=9.5, color=red)

    right = fig.add_subplot(grid[0, 1])
    right.set_title('(b) Compatibility cost and reversal', color=INK)
    right.axvspan(2.78, 3.22, color=red, alpha=.045, linewidth=0)
    right.axhline(float(advantage), color=PALETTE['gray'], linestyle=(0, (4, 3)),
                  linewidth=1.1)
    right.text(.94, float(advantage)+.0025, r'Local advantage $1/20$',
               fontsize=8.5, color=MUTED, ha='left', va='bottom')
    right.plot([1, 2, 3], [float(v) for v in costs], color=blue, linewidth=1.8)
    right.scatter([1, 2], [float(v) for v in costs[:2]], s=40,
                  color=blue, edgecolor='white', linewidth=.7, zorder=4)
    right.scatter([3], [float(costs[2])], s=48, marker='D', color=red,
                  edgecolor='white', linewidth=.7, zorder=4)
    for x, value, label, offset, color in [
            (1, costs[0], r'$0$', (9, 8), blue),
            (2, costs[1], r'$1/24$', (4, -17), blue),
            (3, costs[2], r'$1/18$', (-14, 9), red)]:
        right.annotate(label, (x, float(value)), xytext=offset,
                       textcoords='offset points', fontsize=10, color=color)
    for x, label, color in [(1, r'$A$', blue), (2, r'$A$', blue), (3, r'$B$', red)]:
        right.text(x, .069, label, ha='center', va='center', color=color,
                   fontsize=12, fontweight='semibold')
    right.set(xlim=(.8, 3.22), ylim=(-.004, .075), xticks=[1, 2, 3],
              yticks=[0, .02, .04, .06], xlabel=r'Number of fused views $s$',
              ylabel=r'Compatibility cost $\kappa_A(s)$')
    right.grid(axis='y')
    fig.text(.5, .035, r'$\lambda_A(s)-\lambda_B(s)=1/20-\kappa_A(s)$',
             ha='center', va='center', fontsize=11, color=INK)
    save(fig, 'reversal_mechanism')


def box(ax, x, y, width, height, color, dashed=False):
    patch = FancyBboxPatch((x, y), width, height,
                          boxstyle='round,pad=0,rounding_size=.07',
                          linewidth=.9, edgecolor=color,
                          facecolor=tint(color, .045),
                          linestyle=(0, (4, 3)) if dashed else '-')
    ax.add_patch(patch)
    return x+width/2, y+height/2


def arrow(ax, points, color=None, dashed=False):
    color = color or PALETTE['guide']
    path = DrawingPath(points, [DrawingPath.MOVETO]+[DrawingPath.LINETO]*(len(points)-1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle='-|>', mutation_scale=9,
                                linewidth=.95, color=color,
                                linestyle=(0, (4, 3)) if dashed else '-',
                                shrinkA=0, shrinkB=0))


def make_workflow():
    apply_style()
    blue, red, teal = (PALETTE[k] for k in ('blue', 'vermilion', 'teal'))
    fig, ax = plt.subplots(figsize=(8.7, 3.35))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.02)
    ax.set(xlim=(-.03, 12.65), ylim=(-.06, 4.72))
    ax.axis('off')
    ax.add_patch(FancyBboxPatch((.05, 4.16), 12.5, .48,
                               boxstyle='round,pad=0,rounding_size=.06',
                               facecolor='#F3F5F8', edgecolor='none'))
    ax.text(6.3, 4.4,
            r'Shared baseline: $A,\{H_i\}$, unit trace, $\{C_i\}\rightarrow U_0$; extra budget $B$ bits/source',
            ha='center', va='center', fontsize=9.5, color=INK)
    for x, label in [(.68, 'Local input'), (3., 'Local encoding'),
                     (6.2, 'Central reconstruction'), (9., 'Embedding'), (11.45, 'Decision')]:
        ax.text(x, 3.88, label, ha='center', va='center', fontsize=8.7,
                color=MUTED, fontweight='semibold')

    box(ax, .07, 1.4, 1.23, 1.75, PALETTE['gray'])
    ax.text(.685, 2.53, r'$S_i$', fontsize=17, ha='center', va='center', color=INK)
    ax.text(.685, 2.03, 'Source $i$', fontsize=9, ha='center', va='center', color=MUTED)
    for y, color in [(3.09, red), (1.52, blue)]:
        arrow(ax, [(1.30, 2.275), (1.54, 2.275), (1.54, y), (1.78, y)], color)

    box(ax, 1.78, 2.65, 2.45, .88, red)
    ax.text(3.005, 3.23, 'Spectral encoding', ha='center', va='center',
            fontsize=9.2, color=red, fontweight='semibold')
    ax.text(3.005, 2.91, r'$q_i^*(B),\ p_q(B)$', ha='center', va='center', fontsize=11, color=INK)
    box(ax, 1.78, 1.08, 2.45, .88, blue)
    ax.text(3.005, 1.67, 'Directional response', ha='center', va='center',
            fontsize=9.3, color=blue, fontweight='semibold')
    ax.text(3.005, 1.33, r'$(S_i-C_i)U_0$', ha='center', va='center', fontsize=11, color=INK)

    for y, color in [(3.09, red), (1.52, blue)]:
        arrow(ax, [(4.23, y), (4.8, y)], color)
        ax.text(4.51, y+.18, r'$\leq B$', ha='center', va='bottom', fontsize=8, color=MUTED)
    box(ax, 4.8, 2.65, 2.8, .88, red)
    ax.text(6.2, 3.24, 'Decode + isotropic tail', ha='center', va='center',
            fontsize=9.2, color=red, fontweight='semibold')
    ax.text(6.2, 2.91, 'Fuse + top-r space', ha='center', va='center', fontsize=9.5, color=INK)
    box(ax, 4.8, 1.08, 2.8, .88, blue)
    ax.text(6.2, 1.67, 'Subspace correction', ha='center', va='center',
            fontsize=9.0, color=blue, fontweight='semibold')
    ax.text(6.2, 1.33, r'$\operatorname{orth}(U_0+Z)$', ha='center', va='center', fontsize=10.5, color=INK)

    arrow(ax, [(7.6, 3.09), (7.9, 3.09), (7.9, 2.74), (8.2, 2.74)], red)
    arrow(ax, [(7.6, 1.52), (7.9, 1.52), (7.9, 2.0), (8.2, 2.0)], blue)
    box(ax, 8.2, 1.72, 1.60, 1.30, teal)
    ax.text(9., 2.62, 'Normalize\nrows', ha='center', va='center',
            fontsize=9.1, color=teal, fontweight='semibold')
    ax.text(9., 2.06, r'$\widehat K=\widehat X\widehat X^{\top}$', ha='center', va='center',
            fontsize=10.5, color=INK)
    arrow(ax, [(9.8, 2.37), (10.37, 2.37)], PALETTE['gray'])
    box(ax, 10.37, 1.72, 2.18, 1.30, PALETTE['gray'])
    ax.text(11.46, 2.74, r'Task margin $\mathcal{M}_A(\widehat K)$', ha='center', va='center',
            fontsize=9.2, color=INK, fontweight='semibold')
    ax.text(11.46, 2.32, r'$>0$: reversal', ha='center', va='center', fontsize=9.5, color=red)
    ax.text(11.46, 1.97, r'$\leq0$: retention', ha='center', va='center', fontsize=9.5, color=blue)

    box(ax, 1.78, .12, 3.45, .58, PALETTE['guide'], dashed=True)
    ax.text(3.505, .41, r'Full fusion reference $F_{\mathrm{full}}$',
            ha='center', va='center', fontsize=9.1, color=MUTED)
    arrow(ax, [(.685, 1.4), (.685, .41), (1.78, .41)], dashed=True)
    arrow(ax, [(5.23, .41), (8.2, .41)], dashed=True)
    ax.text(6.7, .59, 'Evaluation only', ha='center', va='bottom', fontsize=8.2, color=MUTED)
    box(ax, 8.2, .12, 4.35, .58, PALETTE['guide'], dashed=True)
    ax.text(10.375, .41, 'AUC / recall / false alarms / recovery',
            ha='center', va='center', fontsize=9.2, color=MUTED)
    arrow(ax, [(11.46, 1.72), (11.46, .70)], dashed=True)
    save(fig, 'detection_workflow')


if __name__ == '__main__':
    make_mechanism()
    make_workflow()
