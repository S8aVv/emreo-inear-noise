"""几段底噪录音并排比较：15–80 Hz 的细谱（0.25 Hz）、稳定的窄带谱线、把这些谱线陷波掉以后 20–50 Hz 的噪声尺度。

    python work/results/wavnoise/compare.py OUT.png "名字=录音.wav" ["名字=录音.wav" ...] [--skip 1]

--skip：每段开头去掉几秒（设备开始录音时有一次冲击）。陷波：每条谱线一个 1 Hz 宽的零相位陷波；为了避开滤波器两端的过渡，
陷波前后的噪声尺度都只用去掉两端各 3 秒之后的部分。陷波也去掉了这 1 Hz 里的宽带噪声，所以这个数略偏低。
只读录音，输出一张图和同名的 .json。
"""
import importlib.util, json, os, sys
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wavnoise', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'emreo', 'reg', 'wavnoise.py'))
wn = importlib.util.module_from_spec(spec); spec.loader.exec_module(wn)
LO, HI, BW, EDGE = 15.0, 80.0, 1.0, 3


def one(path, skip):
    X, fs, _ = wn.read_wav(path); x1 = wn.to_1k(X[:, 0], fs); a, b = int(skip * 1000), len(x1)
    f, P, R, k = wn.median_psd(x1, 1000, [(a, b)], wn.FINE_N); lines, ex, tone = wn.find_lines(f, P, R, lo=LO, min_db=wn.FINE_DB, top=None, hi=HI)
    y = x1.astype(np.float64)
    for l in lines:
        y = signal.filtfilt(*signal.iirnotch(l['hz'], l['hz'] / BW, fs=1000), y, padlen=3000)
    sp = [(a + EDGE * 1000, b - EDGE * 1000)]; band = wn.PASS[wn.MAIN]
    before = 1e3 * wn.noise_scale(wn.band_filter(x1, band), sp)[0]['scale']; after = 1e3 * wn.noise_scale(wn.band_filter(y, band), sp)[0]['scale']
    m = (f >= band[0]) & (f < band[1]); inband = [l for l in lines if band[0] <= l['hz'] < band[1]]
    return dict(seconds=(b - a) / 1000, segments=int(k), scale=before, scale_notched=after, lines=[dict(hz=l['hz'], above_db=l['above_db'], rms=1e3 * l['rms']) for l in lines],
                lines_in_band=1e3 * float(np.sqrt(sum(l['rms'] ** 2 for l in inband))), notched_hz=float(BW * len(inband)),
                quiet_whole_band=1e3 * float(np.sqrt(wn.quietest(f, P, *band)[2] * (band[1] - band[0])))), f, 1e3 * np.sqrt(np.where(tone, R, P))


def main(argv):
    skip = 1.0
    if '--skip' in argv:
        i = argv.index('--skip'); skip = float(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    out, items = argv[0], [a.split('=', 1) for a in argv[1:]]; res = {}; curves = []
    for name, path in items:
        r, f, asd = one(path, skip); res[name] = r; curves.append((name, r, f, asd))
        top = sorted(r['lines'], key=lambda l: -l['rms'])[:5]
        print(f"{name}：{r['seconds']:.0f} s；20–50 Hz 噪声尺度 {r['scale']:.2f} mFS，陷波掉 {len(r['lines'])} 条谱线后 {r['scale_notched']:.2f} mFS（其中 {r['notched_hz']:g} Hz 在频段内）；"
              f"谱线合计 {r['lines_in_band']:.2f}；按最安静的 5 Hz 外推 {r['quiet_whole_band']:.2f}；最大的几条：" + '，'.join('%.2f Hz %.2f' % (l['hz'], l['rms']) for l in top))
    json.dump(res, open(os.path.splitext(out)[0] + '.json', 'w'), ensure_ascii=False, indent=1)

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    BLUE, INK, MUTED, GRID, AXIS, BAND = '#257de0', '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#f1f1f1'
    plt.rcParams.update({'font.family': ['Hiragino Sans GB', 'Arial Unicode MS', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 11})
    n = len(curves); fig, axs = plt.subplots(n, 1, figsize=(10, 2.25 * n + 1.1), dpi=110, sharex=True, sharey=True, squeeze=False); axs = axs[:, 0]
    lo = min(c[3][(c[2] >= LO) & (c[2] <= HI)].min() for c in curves); hi = max(c[3][(c[2] >= LO) & (c[2] <= HI)].max() for c in curves)
    for ax, (name, r, f, asd) in zip(axs, curves):
        m = (f >= LO) & (f <= HI); ax.axvspan(*wn.PASS[wn.MAIN], color=BAND, lw=0); ax.semilogy(f[m], asd[m], color=BLUE, lw=1.3)
        ax.grid(True, which='major', color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, length=0)
        for k, s in ax.spines.items():
            s.set_visible(k in ('left', 'bottom')); s.set_color(AXIS)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(lo / 1.5, hi * 4)
        shown = []
        for l in sorted(r['lines'], key=lambda l: -l['rms']):
            if len(shown) < 4 and all(abs(l['hz'] - h) >= 2.5 for h in shown):              # a label needs 2.5 Hz of room
                shown.append(l['hz']); i = int(np.argmin(np.abs(f - l['hz']))); ax.text(l['hz'], asd[i] * 1.25, '%g' % l['hz'], ha='center', va='bottom', color=INK, fontsize=9)
        ax.set_title(f"{name}：20–50 Hz 噪声尺度 {r['scale']:.2f} mFS，陷波掉谱线后 {r['scale_notched']:.2f} mFS", loc='left', color=INK, fontsize=11.5); ax.set_ylabel('mFS / √Hz', color=MUTED)
    axs[-1].set_xlabel('频率（Hz）；数字是每段里最大的几条谱线的频率，灰色是 20–50 Hz', color=MUTED); axs[-1].set_xlim(LO, HI)
    fig.suptitle('底噪录音的 15–80 Hz 细谱（0.25 Hz 分辨率，4 秒一段的中位数）', x=0.075, y=0.985, ha='left', color=INK, fontsize=13)
    fig.subplots_adjust(left=0.085, right=0.975, top=1 - 0.75 / (2.25 * n + 1.1), bottom=0.6 / (2.25 * n + 1.1), hspace=0.38); fig.savefig(out); plt.close(fig); print('图：' + out)


if __name__ == '__main__':
    main(sys.argv[1:])
