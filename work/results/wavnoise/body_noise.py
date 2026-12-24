"""真耳录音里 20–50 Hz 的噪声来自哪里：突发的动作、心跳，还是一直都有的部分。

用法：python -I body_noise.py 真耳录音.wav 气压计.csv 录音开始时的设备毫秒 设备单独的录音.wav 起秒 止秒 OUT.png

判据（算心跳之前定的）：
  平静的秒：这一秒 20–50 Hz 的 SD 不超过全部秒的中位数的 2 倍；其余算突发。
  心跳时刻：气压计 0.7–3 Hz 波形的峰，再用录音 5–20 Hz 的波形对齐（±80 ms 内找相关最大的位置；不用 20–50 Hz 自己对齐）。
  跟不跟心跳：按心跳对齐后，(1) 20–50 Hz 的有效值在一个心动周期里最响和最静的 100 ms 相差多少倍；
              (2) 用一半心跳的平均波形去减另一半，能去掉多少方差（交叉验证）。
  对照：同样多的随机时刻，走同样的算法，重复 100 次，取第 95 百分位。
话筒没有校准，录音的单位是 mFS；Pa 只用于气压计自己的读数。
"""
import importlib.util
import json
import os
import sys

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wavnoise', os.path.join(HERE, '..', '..', '..', 'emreo', 'reg', 'wavnoise.py'))
wn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wn)

PRE, POST, MAXLAG, BIN, REPS = 300, 600, 80, 100, 100          # ms
BANDS = ((1, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 70), (70, 100), (100, 150))
IDX = np.arange(-PRE, POST)


def band(x, lo, hi):
    return signal.sosfiltfilt(signal.butter(2, [lo, hi], 'bandpass', fs=1000.0, output='sos'), x)


def runs_of(flag):
    runs, i = [], 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j < len(flag) and flag[j]:
                j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    return runs


def valid_ranges(runs):
    return [(a * 1000 + PRE + MAXLAG, b * 1000 - POST - MAXLAG) for a, b in runs if (b - a) * 1000 > PRE + POST + 2 * MAXLAG + 1000]


def keep_inside(t, ranges):
    return np.array([v for v in t if any(a <= v <= b for a, b in ranges)], dtype=int)


def align(z, t0):
    """把每个时刻在 ±MAXLAG 内挪到和平均波形相关最大的位置（三轮）。-> 新时刻, 挪动量的 SD, 和平均波形的平均相关"""
    t = t0.copy()
    for _ in range(3):
        tmpl = z[t[:, None] + IDX[None, :]].mean(0); tmpl = tmpl - tmpl.mean()
        for k, c0 in enumerate(t0):
            seg = z[c0 - PRE - MAXLAG:c0 + POST + MAXLAG]
            t[k] = c0 + int(np.argmax(np.correlate(seg - seg.mean(), tmpl, 'valid'))) - MAXLAG
    E = z[t[:, None] + IDX[None, :]]; tmpl = E.mean(0)
    r = [np.corrcoef(e, tmpl)[0, 1] for e in E]
    return t, float((t - t0).std()), float(np.mean(r))


def locked(y, t):
    """-> 每毫秒的有效值, 100 ms 一格的有效值, 最响/最静, 平均波形能去掉的方差比例（交叉验证）, 平均波形的有效值"""
    E = y[t[:, None] + IDX[None, :]]
    ms = (E ** 2).mean(0); nb = len(IDX) // BIN
    binned = np.sqrt(ms[:nb * BIN].reshape(nb, BIN).mean(1))
    a, b = E[0::2], E[1::2]
    cv = lambda tr, te: 1 - ((te - tr.mean(0)) ** 2).mean() / (te ** 2).mean()
    return np.sqrt(ms), binned, float(binned.max() / binned.min()), float(0.5 * (cv(a, b) + cv(b, a))), float(E.mean(0).std())


def main():
    wav, csv, dev0, dev_wav, da, db, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], float(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
    X, fs, _ = wn.read_wav(wav); x1 = wn.to_1k(X[:, 0], fs); T = len(x1) // 1000
    y = band(x1, 20, 50); z = band(x1, 5, 20)
    sec = np.array([y[i * 1000:(i + 1) * 1000].std() for i in range(T)]) * 1e3
    calm = sec <= 2 * np.median(sec); runs = runs_of(calm); spans = [(a * 1000, b * 1000) for a, b in runs if b - a >= 5]
    res = dict(seconds=T, calm_seconds=int(calm.sum()), per_second=wn.spread(sec), per_second_calm=wn.spread(sec[calm]), per_second_burst=wn.spread(sec[~calm]))
    print('真耳录音 %d 秒；平静的 %d 秒，突发的 %d 秒（判据：这一秒 20–50 Hz 的 SD 超过中位数 %.2f mFS 的 2 倍）' % (T, calm.sum(), (~calm).sum(), np.median(sec)))
    print('  每秒的 20–50 Hz SD（mFS）：平静的秒 中位数 %.2f（%.2f–%.2f）；突发的秒 中位数 %.1f，最大 %.0f' % (np.median(sec[calm]), sec[calm].min(), sec[calm].max(), np.median(sec[~calm]), sec.max()))
    whole = 1e3 * wn.noise_scale(y, [(2000, len(y) - 1000)])[0]['scale']; ns, _ = wn.noise_scale(y, spans); res.update(scale_whole=whole, scale_calm=1e3 * ns['scale'], artefacts_calm=ns['artefacts'])
    print('  噪声尺度（第 36 节的量法）：整段 %.2f mFS；只算平静的部分 %.2f mFS（另丢掉 %.1f%% 的异常窗口）' % (whole, 1e3 * ns['scale'], 100 * ns['artefacts']))

    # 气压计：密封和心跳
    B = np.genfromtxt(csv, delimiter=',', skip_header=1); B = B[np.argsort(B[:, 0])]; tb = (B[:, 0] - dev0) / 1000.0; p = B[:, 1]
    tu = np.arange(max(tb[0], 0), min(tb[-1], T), 1 / 30.0); pu = np.interp(tu, tb, p)
    ph = signal.sosfiltfilt(signal.butter(2, [0.7, 3.0], 'bandpass', fs=30.0, output='sos'), pu)
    bsec = np.array([ph[(tu >= i) & (tu < i + 1)].std() if ((tu >= i) & (tu < i + 1)).sum() > 20 else np.nan for i in range(T)])
    print('气压计：平静的秒里 0.7–3 Hz 的波动中位数 %.2f Pa，突发的秒里 %.1f Pa；20 秒以后耳道里的静压变化不超过 %.0f Pa（一直密封着）' % (np.nanmedian(bsec[calm]), np.nanmedian(bsec[~calm]), np.ptp(pu[tu >= 20] if (tu >= 20).any() else pu) if False else np.percentile(pu[tu >= 90], 99) - np.percentile(pu[tu >= 90], 1)))
    pk, _ = signal.find_peaks(ph, distance=15, prominence=0.5 * np.nanmedian(bsec[calm]))
    # 抛物线插值到毫秒
    tp = []
    for i in pk:
        if 0 < i < len(ph) - 1:
            d = ph[i - 1] - 2 * ph[i] + ph[i + 1]; tp.append(tu[i] + (0.5 * (ph[i - 1] - ph[i + 1]) / d if d else 0) / 30.0)
    ranges = valid_ranges(runs); t0 = keep_inside(np.round(np.array(tp) * 1000).astype(int), ranges)
    ibi = np.diff(t0); ibi = ibi[(ibi > 400) & (ibi < 1500)]; period = float(np.median(ibi))
    print('心跳：气压计里找到 %d 次落在平静段里；间隔中位数 %.0f ms（每分钟 %.0f 次），间隔的 SD %.0f ms' % (len(t0), period, 60000 / period, ibi.std()))
    t, lag_sd, r = align(z, t0)
    print('  用录音 5–20 Hz 对齐：挪动量的 SD %.0f ms，单次心跳和平均波形的平均相关 %.2f' % (lag_sd, r))
    out_bands = {}
    rng = np.random.default_rng(0)
    for name, sig in (('20–50 Hz', y), ('5–20 Hz', z), ('30–40 Hz', band(x1, 30, 40))):
        rms, binned, ratio, frac, tm = locked(sig, t)
        null_ratio, null_frac = [], []
        for _ in range(REPS):
            tr = np.sort(np.concatenate([rng.integers(a, b, size=max(1, int(round(len(t) * (b - a) / sum(q - p_ for p_, q in ranges))))) for a, b in ranges]))
            tr, _, _ = align(z, tr); _, _, nr, nf, _ = locked(sig, tr); null_ratio.append(nr); null_frac.append(nf)
        out_bands[name] = dict(ratio=ratio, frac=frac, template_rms_mfs=1e3 * tm, null_ratio_p95=float(np.percentile(null_ratio, 95)), null_frac_p95=float(np.percentile(null_frac, 95)), binned_mfs=[1e3 * v for v in binned], rms=rms)
        print('  %s：一个心动周期里最响的 100 ms 是最静的 %.2f 倍（随机时刻的第 95 百分位 %.2f 倍）；平均波形能去掉方差的 %.1f%%（随机时刻 %.1f%%）；平均波形的有效值 %.3f mFS'
              % (name, ratio, np.percentile(null_ratio, 95), 100 * frac, 100 * np.percentile(null_frac, 95), 1e3 * tm))
        print('      每 100 ms 的有效值（mFS，从心跳前 %d ms 起）：' % PRE + ' '.join('%.2f' % (1e3 * v) for v in binned))
    # 最静的半个周期
    rms = out_bands['20–50 Hz']['rms']; half = int(period / 2); ms2 = rms ** 2; c = np.concatenate([[0], np.cumsum(ms2)])
    best = min(range(0, len(ms2) - half), key=lambda i: c[i + half] - c[i]); quiet = float(np.sqrt((c[best + half] - c[best]) / half)); full = float(np.sqrt(ms2[:int(period)].mean()))
    res.update(period_ms=period, beats=int(len(t)), quiet_half_mfs=1e3 * quiet, full_cycle_mfs=1e3 * full, quiet_half_start_ms=int(IDX[best]))
    print('  只用每个心动周期里最静的一半（心跳后 %d 到 %d ms）：20–50 Hz 的有效值 %.2f mFS，整个周期是 %.2f mFS（低 %.0f%%）' % (IDX[best], IDX[best] + half, 1e3 * quiet, 1e3 * full, 100 * (1 - quiet / full)))

    # 呼吸：最长的平静段里，20–50 Hz 每 100 ms 的有效值随时间的起伏
    a, b = max(runs, key=lambda r_: r_[1] - r_[0]); e = np.sqrt((y[a * 1000:b * 1000] ** 2).reshape(-1, 100).mean(1))
    f, P = signal.periodogram((e - e.mean()) * signal.get_window('hann', len(e)), 10.0, nfft=1 << 14); m = (f >= 0.1) & (f <= 2.5); med = np.median(P[m])
    mb = (f >= 0.1) & (f <= 0.5); mh = np.abs(f - 1000 / period) <= 0.1
    res.update(breath_hz=float(f[mb][np.argmax(P[mb])]), breath_x=float(P[mb].max() / med), heart_x=float(P[mh].max() / med), envelope_cv=float(e.std() / e.mean()))
    print('20–50 Hz 噪声大小的起伏（最长的平静段 %d–%d 秒，每 100 ms 一个值）：起伏的 SD 是平均值的 %.0f%%；0.1–0.5 Hz（呼吸的范围）里最大的峰在 %.2f Hz，是 0.1–2.5 Hz 中位数的 %.0f 倍；心跳频率处是 %.0f 倍'
          % (a, b, 100 * e.std() / e.mean(), f[mb][np.argmax(P[mb])], P[mb].max() / med, P[mh].max() / med))

    # 频谱：真耳平静段 和 设备单独
    Xd, fsd, _ = wn.read_wav(dev_wav); d1 = wn.to_1k(Xd[:, 0], fsd)
    f1, P1, _, _ = wn.median_psd(x1, 1000, spans, 1000); f2, P2, _, _ = wn.median_psd(d1, 1000, [(int(da * 1000), int(db * 1000))], 1000)
    yd = band(d1, 20, 50); dsec = np.array([yd[i * 1000:(i + 1) * 1000].std() for i in range(int(da), int(db))]) * 1e3
    ear = [1e3 * wn.band_rms(f1, P1, lo, hi) for lo, hi in BANDS]; dev = [1e3 * wn.band_rms(f2, P2, lo, hi) for lo, hi in BANDS]
    res.update(bands=[list(b_) for b_ in BANDS], ear_band_mfs=ear, device_band_mfs=dev, device_per_second_median=float(np.median(dsec)))
    print('各频段的有效值（mFS；中位数谱）：频段  真耳平静段  设备单独  倍数')
    for (lo, hi), u, v in zip(BANDS, ear, dev):
        print('    %3d–%3d Hz   %7.3f   %7.3f   %5.1f' % (lo, hi, u, v, u / v))
    res['bands_locked'] = {k: {kk: vv for kk, vv in v.items() if kk != 'rms'} for k, v in out_bands.items()}
    json.dump(res, open(os.path.splitext(out)[0] + '.json', 'w'), ensure_ascii=False, indent=1)

    # 图
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    BLUE, INK, MUTED, GRID, AXIS, BANDC = '#257de0', '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#f1f1f1'
    plt.rcParams.update({'font.family': ['Hiragino Sans GB', 'Arial Unicode MS', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 11})
    fig = plt.figure(figsize=(11, 8.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.42, wspace=0.2, left=0.07, right=0.93, top=0.9, bottom=0.08)
    axA, axB, axC = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for ax in (axA, axB, axC):
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9.5); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    dm = float(np.median(dsec))
    for a_, b_ in runs_of(~calm):
        axA.axvspan(a_, b_, color=BANDC, lw=0)
    axA.step(np.arange(T), sec, where='post', color=BLUE, lw=1.4); axA.set_yscale('log'); axA.axhline(dm, color=MUTED, lw=1.2)
    axA.text(T + 2, dm, '设备单独\n%.2f' % dm, color=MUTED, fontsize=9, va='center'); axA.text(T + 2, np.median(sec[calm]), '平静时\n%.2f' % np.median(sec[calm]), color=INK, fontsize=9, va='center')
    axA.set_xlim(0, T); axA.set_xlabel('时间（秒）。灰底是突发的秒（动作、吞咽、碰到耳机一类），共 %d 秒' % (~calm).sum(), color=MUTED, fontsize=9.5)
    axA.set_title('真耳录音里每一秒的 20–50 Hz 噪声（SD，mFS，对数刻度）', loc='left', color=INK, fontsize=10.5, pad=6)
    cen = [np.sqrt(lo * hi) for lo, hi in BANDS]; wid = [hi - lo for lo, hi in BANDS]
    axB.axvspan(20, 50, color=BANDC, lw=0)
    axB.plot(cen, [u / np.sqrt(w) for u, w in zip(ear, wid)], color=BLUE, lw=2, marker='o', ms=5); axB.plot(cen, [v / np.sqrt(w) for v, w in zip(dev, wid)], color=MUTED, lw=2, marker='o', ms=5)
    axB.set_xscale('log'); axB.set_yscale('log'); axB.set_xticks([2, 5, 10, 20, 50, 100]); axB.set_xticklabels(['2', '5', '10', '20', '50', '100'])
    axB.text(26, ear[3] / np.sqrt(wid[3]) * 1.9, '真耳，平静段', color=INK, fontsize=9.5); axB.text(2.2, dev[0] / np.sqrt(wid[0]) * 2.6, '设备单独（饭盒里）', color=MUTED, fontsize=9.5)
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for axis in (axA.yaxis, axB.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: '%g' % v)); axis.set_minor_formatter(NullFormatter())
    axB.set_xlabel('频率（Hz）。灰底是 20–50 Hz', color=MUTED, fontsize=9.5); axB.set_title('噪声密度（mFS/√Hz），各频段的平均', loc='left', color=INK, fontsize=10.5, pad=6)
    k = np.ones(50) / 50; sm = np.sqrt(np.convolve(out_bands['20–50 Hz']['rms'] ** 2, k, 'valid')) * 1e3
    axC.plot(IDX[25:25 + len(sm)], sm, color=BLUE, lw=2); axC.axvline(0, color=AXIS, lw=1); axC.set_ylim(0, max(sm) * 1.25)
    axC.axvspan(IDX[best], IDX[best] + half, color=BANDC, lw=0); axC.text(IDX[best] + half / 2, max(sm) * 1.14, '最静的半个周期', color=MUTED, fontsize=9, ha='center')
    axC.set_xlabel('离心跳的时间（ms；心跳间隔 %.0f ms）' % period, color=MUTED, fontsize=9.5)
    axC.set_title('按心跳对齐后 20–50 Hz 的有效值（mFS，%d 次心跳）' % len(t), loc='left', color=INK, fontsize=10.5, pad=6)
    fig.suptitle('真耳里的噪声来自哪里（12 月 22 日的录音）', x=0.07, ha='left', color=INK, fontsize=12.5, y=0.975)
    fig.savefig(out, dpi=110); print('图：' + out)


if __name__ == '__main__':
    main()
