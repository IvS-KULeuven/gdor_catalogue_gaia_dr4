import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

COL1, COL2 = 3.46, 7.0
SHRINK = COL1 / 6.4  # default figure shrunk to one column

mpl.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
    'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'legend.frameon': False,
    'lines.markersize': 6 * SHRINK,
})

# Okabe-Ito
C_G   = '#E69F00'  # gamma Dor / TESS g-mode pulsators
C_S   = '#CC79A7'  # SPB
C_R   = '#0072B2'  # TESS rotators
C_B   = '#D55E00'  # TESS binaries
C_XM  = '#009E73'  # literature cross-match
C_CUT = 'k'        # selection cuts
C_HP, C_MO = '0.1', '0.6'  # high purity / main only
STATUS_COLOUR = {'high purity': '#009E73', 'main only': '#56B4E9', 'not selected': '#D55E00'}
cut_kw = dict(c=C_CUT, ls='--', lw=1.0)

greys_light = LinearSegmentedColormap.from_list('greys_light', plt.cm.Greys(np.linspace(0.08, 0.6, 256)))
cmap_counts = LinearSegmentedColormap.from_list('greys_counts', plt.cm.Greys(np.linspace(0.2, 0.9, 256)))
cmap_recall = plt.get_cmap('cividis').copy()
cmap_recall.set_bad('0.9')


def s_from_default(s):
    return s * SHRINK ** 2


def contour(ax, x, y, color, rng, bins=35, levels=(0.5, 0.9), sigma=1.8, lw=1.0, ls='-'):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 20:
        return
    H, xe, ye = np.histogram2d(x[ok], y[ok], bins=bins, range=rng)
    H = gaussian_filter(H, sigma)
    h = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(h) / h.sum()
    lv = np.unique([h[min(np.searchsorted(cdf, l), len(h) - 1)] for l in levels])
    ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H.T, levels=lv,
               colors=color, linewidths=lw, linestyles=ls)


def savefig(fig, path):
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02)