"""几段录音的时频图（10–90 Hz）和每段的信噪比（dB）。

    python work/results/wavnoise/spectrogram.py OUT.png "名字=录音.wav" ["名字=录音.wav=起,止[;起,止]" ...]

时频图：录音重采样到 1 kHz，4 秒 Hann 窗（0.25 Hz 一格），每 0.5 秒一列，画功率谱密度，单位 dBFS/Hz（相对满量程）。整段都画，
开头的冲击和碰动也在图里。

信噪比：信号是 EMREO 的峰峰值，噪声是 20–50 Hz 的噪声尺度（README 第 36 节的量法，和 wav-noise 一样），
    信噪比(dB) = 20 log10(峰峰值 / 噪声尺度)。
这台设备上还没有测到过 EMREO，峰峰值用的是估计值（9° 时 0.28 mFS，18° 时 0.57 mFS；是估计，不是校准）。公开数据里
这个比值是 1.03（+0.3 dB）。"要平均多少次"是把 N 次扫视平均起来、让信噪比到公开数据单次水平所需的 N（噪声按 1/√N 降）。
噪声只用"=起,止"给的时间段（秒；不给就是去掉第一秒之后的全部）。陷波：每条 15–80 Hz 里高出邻近 6 dB 的谱线一个 1 Hz 宽
的零相位陷波，陷波前后都只用每段两端各缩 3 秒的部分。只读录音，输出一张图和同名的 .json。
"""
import importlib.util, json, os, sys
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wavnoise', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'emreo', 'reg', 'wavnoise.py'))
wn = importlib.util.module_from_spec(spec); spec.loader.exec_module(wn)
FLO, FHI, NPER, STEP = 10.0, 90.0, 4000, 500                                   # spectrogram: band (Hz), window and step (samples at 1 kHz)
LO, HI, BW, EDGE = 15.0, 80.0, 1.0, 3                                          # lines: search band (Hz), notch width (Hz), seconds cut at each end
VMIN, VMAX = -95.0, -40.0                                                      # colour range, dBFS/Hz: below the floor between lines ... the largest steady line
PP, PUBLIC = wn.REF['emreo_pp_mfs'], wn.REF['public_pp_over_scale']


def snr_db(pp, noise):
    return 20 * np.log10(pp / noise)


def num(fmt, v):
    return (fmt % v).replace('-', '−')                                         # a real minus sign in the figure


def one(path, spans_s):
    X, fs, _ = wn.read_wav(path); x1 = wn.to_1k(X[:, 0], fs).astype(np.float64); n = len(x1); band = wn.PASS[wn.MAIN]
    spans = [(int(a * 1000), min(n, int(b * 1000))) for a, b in spans_s] if spans_s else [(1000, n)]
    scale = 1e3 * wn.noise_scale(wn.band_filter(x1, band), spans)[0]['scale']
    f, P, R, k = wn.median_psd(x1, 1000, spans, wn.FINE_N); lines, ex, tone = wn.find_lines(f, P, R, lo=LO, min_db=wn.FINE_DB, top=None, hi=HI)
    y = x1
    for l in lines:
        y = signal.filtfilt(*signal.iirnotch(l['hz'], l['hz'] / BW, fs=1000), y, padlen=3000)
    inner = [(a + EDGE * 1000, b - EDGE * 1000) for a, b in spans]
    before = 1e3 * wn.noise_scale(wn.band_filter(x1, band), inner)[0]['scale']; after = 1e3 * wn.noise_scale(wn.band_filter(y, band), inner)[0]['scale'] if lines else before
    r = dict(seconds=n / 1000, spans_s=[[a / 1000, b / 1000] for a, b in spans], scale=scale, scale_dbfs=20 * np.log10(scale / 1e3), scale_inner=before, scale_notched=after,
             lines=[dict(hz=l['hz'], above_db=l['above_db'], rms=1e3 * l['rms']) for l in lines],
             snr_db={str(d): snr_db(pp, scale) for d, pp in PP.items()}, snr_db_notched={str(d): snr_db(pp, after) for d, pp in PP.items()},
             average_n={str(d): int(np.ceil((PUBLIC * scale / pp) ** 2)) for d, pp in PP.items()})
    ff, tt, S = signal.spectrogram(x1, fs=1000, window='hann', nperseg=NPER, noverlap=NPER - STEP, detrend='constant', scaling='density'); m = (ff >= FLO) & (ff <= FHI)
    return r, tt, ff[m], 10 * np.log10(np.maximum(S[m], 1e-30))


def main(argv):
    out = argv[0]; res = {}; panels = []
    for a in argv[1:]:
        p = a.split('=', 2); spans = [tuple(float(v) for v in s.split(',')) for s in p[2].split(';')] if len(p) > 2 else None
        r, tt, ff, D = one(p[1], spans); res[p[0]] = r; panels.append((p[0], r, tt, ff, D))
    print('信噪比 = 20 log10(估计的 EMREO 峰峰值 / 20–50 Hz 噪声尺度)；峰峰值 9° %g mFS、18° %g mFS（估计）；公开数据 %+.1f dB' % (PP[9], PP[18], snr_db(PUBLIC, 1)))
    print('%-34s %9s %9s %8s %8s   %-22s %s' % ('录音', '噪声 mFS', '噪声 dBFS', '9° dB', '18° dB', '陷波后：噪声 / 9° / 18°', '到公开数据水平要平均（9° / 18°）'))
    for name, r, *_ in panels:
        print('%-34s %9.2f %9.1f %+8.1f %+8.1f   %5.2f / %+6.1f / %+6.1f      %d / %d 次' % (name, r['scale'], r['scale_dbfs'], r['snr_db']['9'], r['snr_db']['18'], r['scale_notched'],
                                                                                 r['snr_db_notched']['9'], r['snr_db_notched']['18'], r['average_n']['9'], r['average_n']['18']))
    json.dump(dict(signal=dict(emreo_pp_mfs=PP, public_pp_over_scale=PUBLIC, public_db=snr_db(PUBLIC, 1)), recordings=res), open(os.path.splitext(out)[0] + '.json', 'w'), ensure_ascii=False, indent=1)

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    INK, MUTED, AXIS = '#191919', '#666666', '#c2c2c2'
    cmap = LinearSegmentedColormap.from_list('one_hue', ['#f3f7fd', '#c4dcf7', '#7fb2ee', '#257de0', '#12509a', '#06254d'])     # one hue, light to dark
    plt.rcParams.update({'font.family': ['Hiragino Sans GB', 'Arial Unicode MS', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 11})
    n = len(panels); H = 1.75 * n + 1.9; fig, axs = plt.subplots(n, 1, figsize=(10, H), dpi=110, squeeze=False); axs = axs[:, 0]
    for ax, (name, r, tt, ff, D) in zip(axs, panels):
        im = ax.imshow(D, origin='lower', aspect='auto', cmap=cmap, vmin=VMIN, vmax=VMAX, extent=[tt[0] - STEP / 2000, tt[-1] + STEP / 2000, ff[0], ff[-1]], interpolation='nearest')
        ax.set_xlim(0, r['seconds']); ax.set_ylim(FLO, FHI); ax.set_yticks([20, 30, 40, 50, 60, 70, 80]); ax.tick_params(colors=MUTED, length=3, color=AXIS, labelsize=9.5)
        for s in ax.spines.values():
            s.set_color(AXIS)
        ax.plot([0, 0], list(wn.PASS[wn.MAIN]), transform=ax.get_yaxis_transform(), color=INK, lw=4, solid_capstyle='butt', clip_on=False)          # the EMREO band
        shown = []                                                              # a label needs 11 Hz of room; a close neighbour joins the label of the larger line
        for l in sorted(r['lines'], key=lambda l: -l['rms'])[:6]:
            near = [g for g in shown if abs(g[0] - l['hz']) < 11]
            if not near and len(shown) < 4:
                shown.append([l['hz'], [l['hz']]])
            elif len(near) == 1 and len(near[0][1]) < 2:
                near[0][1].append(l['hz'])
        for y, hz in shown:
            ax.text(1.006, y, '、'.join('%g' % h for h in sorted(hz)), transform=ax.get_yaxis_transform(), va='center', ha='left', color=INK, fontsize=8.5)
        ax.set_title(f"{name}：20–50 Hz 噪声 {r['scale']:.2f} mFS（{num('%.1f', r['scale_dbfs'])} dBFS）；信噪比 {num('%+.1f', r['snr_db']['9'])} dB（9 度）、{num('%+.1f', r['snr_db']['18'])} dB（18 度）",
                     loc='left', color=INK, fontsize=10.5, pad=4)
        ax.set_ylabel('Hz', color=MUTED, fontsize=9.5)
    axs[-1].set_xlabel('时间（秒，从每段录音开始算；各段长短不同）。左边的黑条是 20–50 Hz，右边的数字是这段里最大的几条谱线（Hz）', color=MUTED, fontsize=9.5)
    fig.suptitle('时频图（10–90 Hz，4 秒窗、0.25 Hz 一格）和信噪比；信噪比按估计的 EMREO 峰峰值算，公开数据是 ' + num('%+.1f', snr_db(PUBLIC, 1)) + ' dB', x=0.065, y=1 - 0.28 / H, ha='left', color=INK, fontsize=12)
    fig.subplots_adjust(left=0.065, right=0.905, top=1 - 0.85 / H, bottom=1.25 / H, hspace=0.62)
    cax = fig.add_axes([0.065, 0.42 / H, 0.42, 0.13 / H]); cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.outline.set_edgecolor(AXIS); cax.tick_params(colors=MUTED, length=3, color=AXIS, labelsize=9.5)
    cax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: num('%d', v)))
    fig.text(0.50, 0.485 / H, '功率谱密度，dBFS/Hz（相对满量程；颜色越深越强，超出两端的按两端画）', color=MUTED, fontsize=9.5, va='center', ha='left')
    fig.savefig(out); plt.close(fig); print('图：' + out)


if __name__ == '__main__':
    main(sys.argv[1:])
