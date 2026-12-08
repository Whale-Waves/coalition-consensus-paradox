"""Shared presentation settings for manuscript figures; no data processing."""

PALETTE = {
    'blue': '#3C5488',
    'vermilion': '#E64B35',
    'teal': '#00A087',
    'purple': '#7A68A6',
    'slate': '#8491B4',
    'gray': '#6B7280',
    'guide': '#9CA3AF',
}


def apply_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 10,
        'axes.titlepad': 9,
        'axes.labelsize': 9.5,
        'axes.labelpad': 5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': .75,
        'axes.edgecolor': '#52565B',
        'axes.axisbelow': True,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'xtick.major.width': .7,
        'ytick.major.width': .7,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'legend.fontsize': 8,
        'legend.frameon': False,
        'legend.handlelength': 2.3,
        'legend.labelspacing': .4,
        'lines.linewidth': 1.65,
        'grid.color': '#D4D8DE',
        'grid.linewidth': .6,
        'grid.alpha': .55,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.dpi': 300,
        'savefig.facecolor': 'white',
    })
