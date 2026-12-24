"""Two checks on the steady lines of a noise recording of the own device.

    python -I work/results/wavnoise/lines_check.py 录音.wav [气压计.csv]

1. Does a line follow the mains?  The frequency of each line is read every 5 s (20-s Hann windows, zero-padded FFT) and its
   wander is compared with the wander of the line near 60 Hz.  A motor that runs from the mains follows it in proportion;
   a line that is locked to a crystal does not move.
2. Does the barometer of the device see the largest line?  The barometer is read about 30 times a second, so a pressure
   oscillation near 29 Hz shows up in its samples (irregular sample times, least-squares sine fit at every frequency).
   Criterion, fixed before the data were looked at: the largest amplitude within 0.1 Hz of the line of the microphone is at
   least 4 times the median amplitude over 28.4-29.4 Hz outside that window (chance under noise alone about 3 in 10,000).
"""
import sys, csv, importlib.util, os
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wavnoise', os.path.join(HERE, '..', '..', '..', 'emreo', 'reg', 'wavnoise.py'))
wn = importlib.util.module_from_spec(spec); spec.loader.exec_module(wn)
LINES = (27.52, 29.08, 32.70, 44.80, 48.00, 48.9, 60.06, 76.41)
WIN, HOP, NF = 20000, 5000, 1 << 21


def track(x1, f0, half=0.3):
    """Frequency (Hz) and RMS (FS) of the largest peak within half of f0, every HOP samples of the 1-kHz signal."""
    w = signal.get_window('hann', WIN); ff = np.fft.rfftfreq(NF, 1e-3); m = (ff > f0 - half) & (ff < f0 + half); F, A = [], []
    for a in range(1000, len(x1) - 3000 - WIN + 1, HOP):
        s = x1[a:a + WIN]; S = np.abs(np.fft.rfft((s - s.mean()) * w, NF))[m]; i = int(np.argmax(S)); F.append(ff[m][i]); A.append(S[i] * 2 / w.sum() / np.sqrt(2))
    return np.array(F), np.array(A)


def barometer(path):
    rows = list(csv.reader(open(path, newline='', encoding='utf-8', errors='replace')))[1:]
    A = np.array(sorted({(float(r[0]), float(r[1]), float(r[2])) for r in rows if len(r) >= 3}))
    return A[:, 0] / 1000.0, A[:, 1], A[:, 2]


def amplitude(t, y, f):
    """RMS amplitude of the least-squares sine at each frequency f (irregular sample times)."""
    out = np.empty(len(f))
    for i in range(0, len(f), 256):
        ph = 2 * np.pi * np.outer(f[i:i + 256], t); c, s = np.cos(ph), np.sin(ph)
        cc, ss, cs = (c * c).sum(1), (s * s).sum(1), (c * s).sum(1); yc, ys = c @ y, s @ y; det = cc * ss - cs ** 2
        a, b = (ss * yc - cs * ys) / det, (cc * ys - cs * yc) / det; out[i:i + 256] = np.sqrt((a * a + b * b) / 2)
    return out


def main(argv):
    wav = argv[0]; X, fs, _ = wn.read_wav(wav); x1 = wn.to_1k(X[:, 0], fs); print(os.path.basename(wav), '%.0f s' % (len(x1) / 1000))
    T = {f0: track(x1, f0) for f0 in LINES}; fm = T[60.06][0]; n = len(fm)
    print('  1. 每 5 秒读一次谱线频率（20 秒窗，共 %d 次；相邻的窗有重叠）' % n)
    print('     谱线        平均频率     频率的 SD      幅度 RMS      跟 60 Hz 那条线的相关   跟着市电走的话 SD 应是')
    for f0 in LINES:
        F, A = T[f0]; r = np.corrcoef(F, fm)[0, 1] if f0 != 60.06 else float('nan')
        print('     %5.2f Hz   %8.4f Hz   %7.4f Hz   %6.3f mFS        %+.2f                 %.4f Hz' % (f0, F.mean(), F.std(), 1e3 * np.median(A), r, fm.std() * F.mean() / fm.mean()))
    if len(argv) < 2:
        return
    t, p, temp = barometer(argv[1]); d = np.diff(t) * 1e3; u, c = np.unique(np.round(d), return_counts=True)
    print('  2. 气压计 %s：%d 个读数，%.1f s；读数间隔（ms：个数）%s' % (os.path.basename(argv[1])[20:40], len(t), t[-1] - t[0], ' '.join('%d:%d' % (a, b) for a, b in zip(u, c) if b >= 3)))
    ok = d < 40; print('     没有丢读数的地方，平均间隔 %.3f ms，即每秒 %.3f 次；间隔超过 40 ms 的有 %d 处' % (d[ok].mean(), 1e3 / d[ok].mean(), int((~ok).sum())))
    q = np.arange(t[0], t[-1], 10.0); print('     每 10 秒的气压中位数（Pa，减去第一个）：', ' '.join('%+.0f' % (np.median(p[(t >= a) & (t < a + 10)]) - np.median(p[(t >= q[0]) & (t < q[0] + 10)])) for a in q), '；第一个是 %.0f Pa；温度 %.2f → %.2f °C' % (np.median(p[(t >= q[0]) & (t < q[0] + 10)]), temp[:30].mean(), temp[-30:].mean()))
    keep = (t > t[0] + 3) & (t < t[-1] - 3); t, p = t[keep], p[keep]; k = 301; pad = np.pad(p, k // 2, mode='edge'); y = p - np.convolve(pad, np.ones(k) / k, 'valid')
    print('     去掉两端各 3 秒和 10 秒滑动平均后，读数的 SD %.2f Pa' % y.std())
    f = np.arange(20.0, 29.4, 0.002); A = amplitude(t, y, f); fl = T[29.08][0].mean(); near = np.abs(f - fl) <= 0.1; ref = (f >= 28.4) & ~near
    i = int(np.argmax(np.where(near, A, 0))); med = np.median(A[ref]); j = int(np.argmax(A))
    print('     话筒里那条线在 %.3f Hz（%.2f mFS）。气压计：它 ±0.1 Hz 之内最大的是 %.3f Hz 处 %.3f Pa（RMS）；28.4–29.4 Hz 其余部分的中位数 %.3f Pa；比值 %.1f（事先定的标准是 4）→ %s' % (fl, 1e3 * np.median(T[29.08][1]), f[i], A[i], med, A[i] / med, '看到了' if A[i] >= 4 * med else '没有看到'))
    print('     20–29.4 Hz 整个范围里最大的是 %.3f Hz 处 %.3f Pa；整个范围的中位数 %.3f Pa' % (f[j], A[j], np.median(A)))
    if A[i] >= 4 * med:
        print('     话筒 RMS ÷ 气压计 RMS = %.4f FS/Pa（气压计对 29 Hz 的响应不清楚，它读小了的话这个数偏大）' % (np.median(T[29.08][1]) / A[i]))


if __name__ == '__main__':
    main(sys.argv[1:])
