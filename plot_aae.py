import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_TEMP_DIR = Path(__file__).resolve().parent / 'temp'
_R50_CH_JSON = _TEMP_DIR / 'r50-tiny-ch.json'
_R50_DENSE_JSON = _TEMP_DIR / 'r50-tiny-dense.json'
_PLOT_OUT = _TEMP_DIR / 'r50-tiny_val_acc_mean_std.png'


def load_val_acc_history(json_path: Path) -> list:
    with json_path.open(encoding='utf-8') as f:
        data = json.load(f)
    return data['training_histories']['val_acc_history']


def read_r50_tiny_val_acc_histories() -> tuple[list, list]:
    ch_val_acc = load_val_acc_history(_R50_CH_JSON)
    dense_val_acc = load_val_acc_history(_R50_DENSE_JSON)
    return ch_val_acc, dense_val_acc


def smooth_moving_average_1d(y: np.ndarray, window: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).ravel()
    w = int(window)
    if w <= 1:
        return y.copy()
    kernel = np.ones(w, dtype=np.float64) / w
    pad_left = (w - 1) // 2
    pad_right = (w - 1) - pad_left
    y_pad = np.pad(y, (pad_left, pad_right), mode='edge')
    return np.convolve(y_pad, kernel, mode='valid')


def smooth_runs(runs: list | np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(runs, dtype=np.float64)
    if window <= 1:
        return arr
    return np.stack([smooth_moving_average_1d(row, window) for row in arr], axis=0)


def runs_mean_std(runs: list | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(runs, dtype=np.float64)
    mean = arr.mean(axis=0)
    n = arr.shape[0]
    if n < 2:
        std = np.zeros_like(mean)
    else:
        std = arr.std(axis=0, ddof=1)
    epochs = np.arange(1, mean.shape[0] + 1)
    return epochs, mean, std


def aae_mean_se_from_history_lists(
    history_lists: list,
    max_epochs: int | None = None,
) -> tuple[float | None, float | None]:
    """
    Same as manage.table / _aae_mean_and_se_from_history_lists:
    per run, AAE run = mean of that run's val acc series; then mean and SE across runs.
    """
    if not history_lists:
        return None, None
    per_run_means = []
    for hist in history_lists:
        if not hist:
            continue
        if max_epochs is not None:
            hist = hist[:max_epochs]
        if not hist:
            continue
        per_run_means.append(sum(hist) / len(hist))
    if not per_run_means:
        return None, None
    avg = sum(per_run_means) / len(per_run_means)
    if len(per_run_means) == 1:
        return avg, 0.0
    se = statistics.pstdev(per_run_means) / math.sqrt(len(per_run_means))
    return avg, se


def final_epoch_mean_val_acc(history_lists: list) -> float | None:
    """Mean validation accuracy at the last epoch, averaged across runs."""
    if not history_lists:
        return None
    arr = np.asarray(history_lists, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 1:
        return None
    return float(arr[:, -1].mean())


def plot_val_acc_mean_std(
    ch_runs: list,
    dense_runs: list,
    out_path: Path | None = None,
    smooth_window: int = 1,
) -> None:
    fig, (ax_line, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.5),
        dpi=120,
        gridspec_kw={'width_ratios': [3.2, 1], 'wspace': 0.28},
    )

    colors = {'dense': '#0173B2', 'chtss': '#DE8F05'}

    for runs, label, key in (
        (dense_runs, 'Dense', 'dense'),
        (ch_runs, 'CHTss(CM)', 'chtss'),
    ):
        color = colors[key]
        arr = smooth_runs(runs, smooth_window)
        x, mean, std = runs_mean_std(arr)
        low = np.clip(mean - std, 0.0, 100.0)
        high = np.clip(mean + std, 0.0, 100.0)
        ax_line.fill_between(x, low, high, color=color, alpha=0.25, linewidth=0)
        ax_line.plot(x, mean, color=color, label=label, linewidth=1.8)

    bar_labels = ['Dense', 'CHTss(CM)']
    bar_means = []
    bar_se = []
    bar_colors_list = []
    for runs, key in ((dense_runs, 'dense'), (ch_runs, 'chtss')):
        m, s = aae_mean_se_from_history_lists(runs)
        if m is None:
            m, s = 0.0, 0.0
        bar_means.append(m)
        bar_se.append(s if s is not None else 0.0)
        bar_colors_list.append(colors[key])

    x_bar = np.arange(len(bar_labels))
    ax_bar.bar(
        x_bar,
        bar_means,
        yerr=bar_se,
        color=bar_colors_list,
        capsize=4,
        width=0.55,
        error_kw={'linewidth': 1.2},
    )
    ax_bar.set_xticks(x_bar)
    ax_bar.set_xticklabels(bar_labels)
    ax_bar.set_ylabel('Validation AAE (%)')
    ax_bar.grid(True, axis='y', alpha=0.3)
    ax_bar.set_ylim(30, 50)

    delta_pp = float(bar_means[1] - bar_means[0])
    m0, m1 = float(bar_means[0]), float(bar_means[1])
    x_mid = (float(x_bar[0]) + float(x_bar[1])) / 2
    x_mark = x_mid - 0.35
    mark_color = '#333333'
    for mi in bar_means:
        ax_bar.axhline(
            float(mi),
            color=mark_color,
            linestyle='--',
            linewidth=1.0,
            zorder=4,
        )
    y_lo_mark, y_hi_mark = min(m0, m1), max(m0, m1)
    if abs(y_hi_mark - y_lo_mark) > 1e-9:
        ax_bar.annotate(
            '',
            xy=(x_mark, y_hi_mark),
            xytext=(x_mark, y_lo_mark),
            arrowprops=dict(
                arrowstyle='<->',
                color=mark_color,
                lw=1.2,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=5,
        )
    ax_bar.text(
        x_mark + 0.08,
        (y_lo_mark + y_hi_mark) / 2,
        f'{delta_pp:+.2f}%',
        ha='left',
        va='center',
        fontsize=9,
        color='#222222',
        zorder=6,
    )

    ax_line.set_title(
        '(A) Validation accuracy versus training epoch',
        loc='left',
        x=0.22,
        fontsize=11,
    )
    ax_line.set_xlabel('Epoch')
    ax_line.set_ylabel('Validation accuracy (%)')
    ax_line.legend(loc='upper left')
    ax_line.grid(True, alpha=0.3)
    ax_line.set_xlim(x[0], x[-1])

    ax_bar.set_title(
        '(B) Area across epochs',
        loc='left',
        fontsize=11,
    )

    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.18)

    if out_path is not None:
        fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--smooth-window',
        type=int,
        default=1,
        help='sliding mean window per seed before mean±std (1 = no smoothing)',
    )
    args = parser.parse_args()

    ch_hist, dense_hist = read_r50_tiny_val_acc_histories()
    print('r50-tiny-ch val_acc_history:', len(ch_hist), 'runs')
    print('r50-tiny-dense val_acc_history:', len(dense_hist), 'runs')
    if ch_hist:
        print('ch first run epochs:', len(ch_hist[0]))
    plot_val_acc_mean_std(
        ch_hist,
        dense_hist,
        out_path=_PLOT_OUT,
        smooth_window=args.smooth_window,
    )
    print('saved:', _PLOT_OUT)

    dense_final = final_epoch_mean_val_acc(dense_hist)
    ch_final = final_epoch_mean_val_acc(ch_hist)
    print('Final epoch mean validation accuracy (%):')
    print(
        f'  Dense: {dense_final:.4f}'
        if dense_final is not None
        else '  Dense: N/A',
    )
    print(
        f'  CHTss(CM): {ch_final:.4f}'
        if ch_final is not None
        else '  CHTss(CM): N/A',
    )

    d_aae, d_se = aae_mean_se_from_history_lists(dense_hist)
    c_aae, c_se = aae_mean_se_from_history_lists(ch_hist)
    print('Bar plot (AAE-valid, mean ± SE, %):')
    if d_aae is not None and d_se is not None:
        print(f'  Dense: {d_aae:.4f} ± {d_se:.4f}')
    else:
        print('  Dense: N/A')
    if c_aae is not None and c_se is not None:
        print(f'  CHTss(CM): {c_aae:.4f} ± {c_se:.4f}')
    else:
        print('  CHTss(CM): N/A')
