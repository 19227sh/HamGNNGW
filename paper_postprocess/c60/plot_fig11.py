"""Replot C60 frontier errors from the saved per-structure table."""
from pathlib import Path
import csv,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,FormatStrFormatter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
with (ROOT/'plot_tables/qp_errors_per_structure.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=[r for r in csv.DictReader(f) if r['method']=='reordered']
summary=json.loads((ROOT/'reference_statistics.json').read_text())
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.0,
    'mathtext.fontset': 'dejavusans',
    'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5, 'axes.linewidth': .8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
})
SIZE = (7.2, 2.7)


def apply_reference_panel_layout(fig, axes):
    bounds=json.loads((ROOT/'layout.json').read_text())
    for ax,box in zip(axes,bounds):ax.set_position(box)
    return {'axes_bounds_figure_fraction':bounds}


def export(fig, stem):
    # Fixed canvas: do not tightly crop and inadvertently change the displayed font scale.
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    displayed_text = list(fig.texts)
    for axis in fig.axes:
        displayed_text.extend(axis.texts)
        displayed_text.extend([axis.xaxis.label, axis.yaxis.label, axis.title])
        displayed_text.extend(t.label1 for t in axis.xaxis.get_major_ticks()
                              if axis.get_xlim()[0] <= t.get_loc() <= axis.get_xlim()[1])
        displayed_text.extend(t.label1 for t in axis.yaxis.get_major_ticks()
                              if axis.get_ylim()[0] <= t.get_loc() <= axis.get_ylim()[1])
    for legend in fig.legends:
        displayed_text.extend(legend.texts)
    for item in displayed_text:
        if not item.get_visible() or not item.get_text():
            continue
        bounds = item.get_window_extent(renderer)
        canvas = fig.bbox
        assert bounds.x0 >= canvas.x0 - 1 and bounds.x1 <= canvas.x1 + 1, item.get_text()
        assert bounds.y0 >= canvas.y0 - 1 and bounds.y1 <= canvas.y1 + 1, item.get_text()
    plt.close(fig)


stats = {}
absolute_errors = {}
for q in ('HOMO', 'LUMO', 'gap'):
    group = [r for r in rows if r['quantity'] == q]
    assert len(group) == 10
    target = np.array([float(r['target_eV']) for r in group])
    pred = np.array([float(r['prediction_eV']) for r in group])
    absolute = np.abs(pred - target) * 1000
    absolute_errors[q] = absolute
    relative = np.abs(pred - target) / np.abs(target) * 100
    stats[q] = {
        'MAE_meV': float(absolute.mean()), 'absolute_SD_meV': float(absolute.std(ddof=1)),
        'MAPE_percent': float(relative.mean()),
        'relative_SD_percentage_points': float(relative.std(ddof=1)),
    }
    assert np.isclose(stats[q]['MAE_meV'], summary['qp_statistics']['reordered'][q]['MAE_meV'])
    assert np.isclose(stats[q]['absolute_SD_meV'], summary['qp_statistics']['reordered'][q]['absolute_error_SD_sample_meV'])

fig, axes = plt.subplots(1, 2, figsize=SIZE, dpi=300)
figure2_layout = apply_reference_panel_layout(fig, axes)
panels = [
    ('MAE_meV', 'absolute_SD_meV', 'Mean absolute error (meV)', (0, 19), 5, '.2f', .45),
    ('MAPE_percent', 'relative_SD_percentage_points', 'Mean absolute relative error (%)',
     (0, .40), .1, '.3f', .011),
]
for index, (ax, panel) in enumerate(zip(axes, panels)):
    key, sd_key, label, limits, step, fmt, pad = panel
    for j, (q, color) in enumerate(zip(('HOMO', 'LUMO', 'gap'), ('#4c78a8', '#f58518', '#54a24b'))):
        mean, sd = stats[q][key], stats[q][sd_key]
        if index == 0:
            ax.bar(j, mean, width=.56, color=color, alpha=.16,
                   edgecolor=color, linewidth=.8, zorder=1)
            offsets = np.array([-.16, .12, -.07, .19, -.20, .03, .15, -.12, .07, -.02])
            dots = ax.scatter(j + offsets, absolute_errors[q], color=color,
                              marker=('o', 's', '^')[j], s=17,
                              edgecolors='white', linewidths=.35, zorder=3)
            assert len(dots.get_offsets()) == 10
            ax.errorbar(j, mean, yerr=sd, fmt='D', markersize=3.5,
                        color='#222222', elinewidth=.85, capsize=3,
                        capthick=.85, zorder=4)
            label_y = max(float(absolute_errors[q].max()), mean + sd) + pad
            ax.text(j, label_y, f'{mean:.2f} ± {sd:.2f}',
                    ha='center', va='bottom', fontsize=7.5)
        else:
            ax.bar(j, mean, width=.56, color=color, alpha=.16,
                   edgecolor=color, linewidth=.8, yerr=sd, capsize=3,
                   error_kw={'elinewidth': .85, 'capthick': .85, 'ecolor': '#222222'})
            ax.text(j, mean + sd + pad, format(mean, fmt) + '%',
                    ha='center', va='bottom', fontsize=8.0)
    ax.set(xlim=(-.6, 2.6), ylim=limits, xticks=[0, 1, 2],
           xticklabels=['HOMO', 'LUMO', 'GAP'], ylabel=label)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    if index:
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.text(.045, .95, '(a)' if index == 0 else '(b)', transform=ax.transAxes,
            ha='left', va='top', fontsize=8.5)
export(fig, 'fig11_c60_frontier_errors')
(OUT / 'fig2_reference_layout_checks.json').write_text(
    json.dumps(figure2_layout, indent=2) + '\n', encoding='utf-8')
