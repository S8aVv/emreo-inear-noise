"""Exact frequency and size of each steady line in several recordings, to see whether the lines move between recordings.

    python -I work/results/wavnoise/line_freqs.py "名字=录音.wav=起,止" ...

One Hann window over the whole span, zero-padded FFT, largest peak within 0.02 Hz (0.012 Hz for the pair near 32.7 Hz) of the
expected frequency.  A line whose peak is less than 10 times the median of its neighbourhood (0.3-2 Hz away) is not listed.
A line that the device made from its own sample clock would have exactly the same frequency in every recording, because the
frequency is read with that same clock.
"""
import sys, os, importlib.util
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wavnoise', os.path.join(HERE, '..', '..', '..', 'emreo', 'reg', 'wavnoise.py'))
wn = importlib.util.module_from_spec(spec); spec.loader.exec_module(wn)
LINES = (27.517, 29.083, 32.698, 32.749, 37.25, 44.80, 48.004, 57.32, 58.166, 59.091, 60.056, 62.709, 66.863, 76.414, 87.25, 119.96)


def main(argv):
    names, T = [], {}
    for a in argv:
        name, path, sp = a.split('=', 2); lo, hi = (float(v) for v in sp.split(',')); X, fs, _ = wn.read_wav(path); x1 = wn.to_1k(X[:, 0], fs); s = x1[int(lo * 1000):int(hi * 1000)]; n = len(s)
        NF = 1 << 23; w = signal.get_window('hann', n); S = np.abs(np.fft.rfft((s - s.mean()) * w, NF)) * 2 / w.sum() / np.sqrt(2) * 1e3; ff = np.fft.rfftfreq(NF, 1e-3); names.append(name)
        for c in LINES:
            half = 0.012 if 32.6 < c < 32.8 else (0.06 if c > 100 else 0.02); m = np.abs(ff - c) <= half; far = (np.abs(ff - c) < 2) & (np.abs(ff - c) > 0.3); j = int(np.argmax(S[m]))
            edge = j in (0, int(m.sum()) - 1); T[name, c] = (ff[m][j], S[m][j], S[m][j] / np.median(S[far]), edge)
    print('频率（Hz）；括号里是 RMS（mFS）；"—" 是不到邻近中位数的 10 倍，或者峰不在搜索范围内')
    print('%-10s' % '谱线' + ''.join('%-24s' % n for n in names))
    for c in LINES:
        print('%-10s' % ('%.2f' % c) + ''.join(('%-24s' % ('%.4f（%.2f）' % T[n, c][:2])) if T[n, c][2] >= 10 and not T[n, c][3] else '%-24s' % '—' for n in names))
    ref = names[0]; print('\n相对 %s 的频率变化（ppm，百万分之一）' % ref); print('%-10s' % '谱线' + ''.join('%-24s' % n for n in names[1:]))
    for c in LINES:
        if T[ref, c][2] >= 10 and not T[ref, c][3]:
            print('%-10s' % ('%.2f' % c) + ''.join(('%-24s' % ('%+.0f' % (1e6 * (T[n, c][0] / T[ref, c][0] - 1)))) if T[n, c][2] >= 10 and not T[n, c][3] else '%-24s' % '—' for n in names[1:]))


if __name__ == '__main__':
    main(sys.argv[1:])
