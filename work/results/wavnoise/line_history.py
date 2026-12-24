"""这台设备历史上每一段录音里，那几条谱线在不在。

用法：python -I line_history.py 列表.txt      （列表里一行一个 wav 路径，文件名里要有 Recording_N_<13 位毫秒时间>）

判据（看数据之前定的，和 line_freqs.py 相同）：谱线频率 ±0.03 Hz 内的最大值，不小于旁边
0.3-2 Hz 处中位数的 10 倍，算“有”。去掉开头 2 秒和结尾 1 秒；短于 15 秒的不算。
幅度是有效值（mFS）；每条线给“幅度/倍数”，有的在前面标 *。
"""
import importlib.util
import os
import re
import sys
import time

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wavnoise', os.path.join(HERE, '..', '..', '..', 'emreo', 'reg', 'wavnoise.py'))
wn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wn)

LINES = (29.083, 32.698, 32.749, 60.056, 48.004)
HALF, NEAR, FAR, TIMES, MIN_S = 0.03, 0.3, 2.0, 10.0, 15.0


def measure(x1):
    s = x1[2000:len(x1) - 1000]
    nf = min(1 << 23, 1 << int(np.ceil(np.log2(8 * len(s)))))
    w = signal.get_window('hann', len(s))
    S = np.abs(np.fft.rfft((s - s.mean()) * w, nf)) * 2 / w.sum() / np.sqrt(2) * 1e3
    ff = np.fft.rfftfreq(nf, 1e-3)
    out = []
    for c in LINES:
        d = np.abs(ff - c)
        amp = S[d <= HALF].max()
        floor = np.median(S[(d > NEAR) & (d < FAR)])
        out.append((amp, amp / floor))
    return out


def main():
    seen, rows = set(), []
    for p in open(sys.argv[1]).read().split('\n'):
        m = re.search(r'Recording_(\d+)_(\d{13})', p)
        if not m or 'first103s' in p:
            continue
        key = (int(m.group(2)), os.path.getsize(p))
        if key in seen or key[1] < 1000:
            continue
        seen.add(key)
        rows.append((key[0], p))
    print('判据：±%.2f Hz 内最大值 ≥ 旁边中位数的 %.0f 倍算有（标 *）。幅度是有效值 mFS，后面是倍数。' % (HALF, TIMES))
    print('%-16s %-28s %6s %6s  ' % ('时间', '文件', '采样率', '秒') + '  '.join('%13s' % ('%.2f Hz' % c) for c in LINES))
    for ms, p in sorted(rows):
        X, fs, _ = wn.read_wav(p)
        dur = len(X) / fs
        name = os.path.basename(p)[:28]
        when = time.strftime('%Y-%m-%d %H:%M', time.localtime(ms / 1000))
        if dur < MIN_S:
            print('%-16s %-28s %6d %6.0f  太短，不算' % (when, name, fs, dur))
            continue
        res = measure(wn.to_1k(X[:, 0], fs))
        print('%-16s %-28s %6d %6.0f  ' % (when, name, fs, dur) + '  '.join('%1s%6.3f/%4.0fx' % ('*' if r >= TIMES else '', a, r) for a, r in res))


if __name__ == '__main__':
    main()
