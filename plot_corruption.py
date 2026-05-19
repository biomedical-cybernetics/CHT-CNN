import csv
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


_CORRUPT_ROOT = Path(__file__).resolve().parent / 'temp' / 'corrupt'
_CSV_NAME = 'accuracy_by_severity.csv'
# 从左到右：CIFAR-10、CIFAR-100、Tiny
_PANELS: list[tuple[str, str]] = [
    ('corruption_eval_cifar10', 'CIFAR-10-C'),
    ('corruption_eval_cifar100', 'CIFAR-100-C'),
    ('tinyimagenet_eval_results', 'Tiny ImageNet-C'),
]
_OUT_PATH = _CORRUPT_ROOT / 'accuracy_by_severity_ch_vs_dense.png'


def _load_ch_dense_series(csv_path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    ch_pts: list[tuple[int, float]] = []
    dense_pts: list[tuple[int, float]] = []
    with csv_path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fam = (row.get('family') or '').strip()
            sev_s = (row.get('severity') or '').strip()
            acc_s = (row.get('accuracy') or '').strip()
            if not sev_s or not acc_s:
                continue
            sev = int(sev_s)
            acc = float(acc_s)
            if fam == 'ch':
                ch_pts.append((sev, acc))
            elif fam == 'dense':
                dense_pts.append((sev, acc))
    ch_pts.sort(key=lambda t: t[0])
    dense_pts.sort(key=lambda t: t[0])
    return ch_pts, dense_pts


def _mean_over_severities(pts: list[tuple[int, float]]) -> float:
    if not pts:
        return float('nan')
    return sum(acc for _, acc in pts) / len(pts)


def _inset_y_bounds(lo_h: float, hi_h: float) -> tuple[float, float]:
    """根据两根柱的高度给出 inset 纵轴下、上界（含边距）。"""
    span = hi_h - lo_h
    if span < 1e-6:
        mid = 0.5 * (lo_h + hi_h)
        pad = max(mid * 0.02, 0.4)
        return max(0.0, mid - pad), mid + pad
    pad_lo = max(0.45 * span, 0.06)
    pad_hi = max(0.65 * span, 0.10)
    return max(0.0, lo_h - pad_lo), hi_h + pad_hi


def main() -> None:
    panel_rows: list[
        tuple[str, str, list[tuple[int, float]], list[tuple[int, float]], list[float], float, float]
    ] = []
    for subdir, title in _PANELS:
        csv_path = _CORRUPT_ROOT / subdir / _CSV_NAME
        if not csv_path.is_file():
            raise FileNotFoundError(f'missing {csv_path}')
        ch_pts, dense_pts = _load_ch_dense_series(csv_path)
        if not ch_pts or not dense_pts:
            raise ValueError(f'need both ch and dense rows in {csv_path}')
        mean_ch = _mean_over_severities(ch_pts)
        mean_dense = _mean_over_severities(dense_pts)
        heights = [mean_ch, mean_dense]
        lo_h, hi_h = min(heights), max(heights)
        btm, top = _inset_y_bounds(lo_h, hi_h)
        panel_rows.append((subdir, title, ch_pts, dense_pts, heights, btm, top))

    inset_span = max(top - btm for *_, btm, top in panel_rows)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for ax, row in zip(axes, panel_rows):
        subdir, title, ch_pts, dense_pts, heights, btm, top = row
        sx_ch, sy_ch = zip(*ch_pts)
        sx_d, sy_d = zip(*dense_pts)
        (ln_ch,) = ax.plot(sx_ch, sy_ch, marker='o', color='C1', label='CHTss(CM)')
        (ln_d,) = ax.plot(sx_d, sy_d, marker='s', color='C0', label='Dense')
        ax.set_title(title)
        ax.set_xlabel('Severity')
        ax.set_ylabel('Accuracy (%)')
        ax.grid(True, alpha=0.3)

        dense_by_sev = dict(dense_pts)
        for sev, y_ch in ch_pts:
            y_d = dense_by_sev.get(sev)
            if y_d is None or y_d == 0:
                continue
            lo, hi = min(y_ch, y_d), max(y_ch, y_d)
            pct = (hi - lo) / lo * 100.0
            sign = '+' if y_ch >= y_d else '-'
            ax.annotate(
                f'{sign}{pct:.2f}%',
                xy=(sev, y_ch),
                xytext=(0, 13),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=7,
                color='black',
            )

        axins = inset_axes(ax, width='38%', height='40%', loc='lower left', borderpad=0.55)
        close_ = 0.05
        bar_centers = [0.27 + close_, 0.73 - close_]
        bars = axins.bar(
            bar_centers,
            heights,
            align='center',
            color=[ln_ch.get_color(), ln_d.get_color()],
            width=0.20,
            edgecolor='0.25',
            linewidth=0.45,
        )
        axins.set_xlim(0.06, 0.94)
        center_y = 0.5 * (btm + top)
        half = 0.5 * inset_span
        y_lo = center_y - half
        y_hi = center_y + half
        if y_lo < 0.0:
            y_lo = 0.0
            y_hi = y_lo + inset_span
        axins.set_ylim(y_lo, y_hi)
        for bar, h in zip(bars, heights):
            axins.text(
                bar.get_x() + bar.get_width() / 2,
                h,
                f'{h:.2f}',
                ha='center',
                va='bottom',
                fontsize=7,
                color='black',
            )
        axins.set_xticks([])
        axins.set_yticks([])
        axins.grid(False)
        for spine in axins.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor('black')
            spine.set_linewidth(0.9)

    axes[2].legend(loc='upper right', fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.14, top=0.88, wspace=0.28)
    fig.savefig(_OUT_PATH, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {_OUT_PATH}')


if __name__ == '__main__':
    main()
