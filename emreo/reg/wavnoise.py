"""Noise floor of a WAV recording made with the in-ear device: the measures of section 36, for any recording.

    python -m emreo wav-noise FILE.wav [FILE2.wav ...] [--span START END]... [--channel K] [--fig OUT.png] [--json OUT.json] [--limit MFS]
    python emreo/reg/wavnoise.py FILE.wav ...        (this file needs only numpy and scipy, and matplotlib for --fig)

Units: the microphone is not calibrated, so every level is a share of full scale. 1 mFS = 1/1000 of full scale (32.768 counts at
16 bits); dBFS = 20 log10(RMS / full scale), so a full-scale sine reads -3 dBFS.

What is measured
  noise scale  the number section 36 divides a recording by: the recording at 1 kHz, windows of 150 ms every 5 ms with their
               least-squares line removed, windows whose largest sample is above 8 robust SD dropped as artefacts, SD of the rest.
               Three versions: no band-pass, zero-phase 20-70 Hz and 20-50 Hz (the band-passes of sections 36 and 36.10).
  spectrum     one-second Hann segments, half overlapping, median over the segments, so that a click or a movement does not set
               the floor; RMS in bands, the quantisation floor of the file's bit depth, narrow lines that stand 10 dB above their
               neighbours, mains at 50 and 60 Hz. The median of a noise bin is corrected for its bias (ln 2), the bins of a line
               are not, so that a steady hum is not read 1.6 dB too high.
  the EMREO    the same at 0.25 Hz (four-second segments of the 1-kHz recording): steady lines between 15 and 80 Hz that stand 6 dB
  band, fine   above their neighbours, what the lines inside 20-50 Hz add up to, and the quietest 5 Hz of the band with what the
               whole band would read if it were all that quiet: an upper estimate of what the device itself adds, if its own noise is
               flat across the band.
  drift        the 20-50 Hz level of every second, and the seconds that are above twice the median.
  --limit      the only pass / fail: the 20-50 Hz noise scale against a limit that the caller gives. There is no built-in limit.

--span START END (seconds, may be repeated) restricts everything to those parts of the recording, e.g. to leave out the start.
"""
import argparse, json, math, os, sys, wave
import numpy as np
from scipy import signal

PRE, POST, HOP = 50, 100, 5; WIN = PRE + POST                       # the window of section 36: ms at 1 kHz, one window every HOP ms
PASS = {'none': None, '20-70': (20.0, 70.0), '20-50': (20.0, 50.0)} # the band-passes of section 36 (order 2, forwards and backwards)
MAIN = '20-50'                                                      # the version that --limit, the drift and the headline use
NAME = {'none': '不带通', '20-70': '20–70 Hz', '20-50': '20–50 Hz'}
SHARE_BANDS = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 70), (70, None)]            # the table of section 36.2 (None: up to 500 Hz)
BANDS = [(1, 10), (10, 20), (20, 50), (50, 70), (70, 150), (150, 500), (500, 2000), (2000, 10000), (10000, None)]
MAXWIN, MAXSEG = 200_000, 600                                       # caps on the windows and the spectrum segments of a long recording
LINE_DB, OUT_X = 10.0, 2.0                                          # a line: this far above its neighbours; a loud second: this many medians
FINE_N, FINE_DB, FINE_HZ, QUIET_HZ = 4000, 6.0, (15.0, 80.0), 5.0   # the fine look at the EMREO band: 0.25-Hz bins, lines 6 dB up, 15-80 Hz
# README section 36: the first own recording (in the ear, during the task, both blocks), and the size of the EMREO expected on this
# device at 10-40 Hz (an estimate from the sensitivity, not a calibration); in the public data the peak-to-peak of a person's mean
# waveform is 1.03 noise scales (median over people).
REF = dict(first={'none': 3.08, '20-70': 1.11, '20-50': 1.09}, emreo_pp_mfs={9: 0.28, 18: 0.57}, public_pp_over_scale=1.03)


def read_wav(path):
    """-> (x (samples, channels) in units of full scale, sampling rate, bits). Integer PCM of 8, 16, 24 or 32 bits."""
    try:
        with wave.open(path, 'rb') as w:
            nc, sw, fs = w.getnchannels(), w.getsampwidth(), w.getframerate(); raw = w.readframes(w.getnframes())
    except OSError as e:
        raise SystemExit(f'{path}: 打不开（{e.strerror or e}）')
    except (wave.Error, EOFError) as e:
        raise SystemExit(f'{path}: 不是整数 PCM 的 WAV 文件（{e}）')
    raw = raw[:len(raw) // (sw * nc) * (sw * nc)]
    if sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
    elif sw == 2:
        x = np.frombuffer(raw, '<i2').astype(np.float64) / 2 ** 15
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32); v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (v - ((v & 0x800000) << 1)).astype(np.float64) / 2 ** 23
    elif sw == 4:
        x = np.frombuffer(raw, '<i4').astype(np.float64) / 2 ** 31
    else:
        raise SystemExit(f'{path}: {8 * sw} 位的采样不支持')
    return x.reshape(-1, nc), int(fs), 8 * sw


def to_1k(x, fs):
    """The recording at 1 kHz (polyphase, anti-alias FIR inside), as work/results/own1/align.py makes it."""
    g = math.gcd(1000, int(fs)); return signal.resample_poly(x, 1000 // g, int(fs) // g)


def band_filter(x, band, fs=1000.0):
    """Zero-phase band-pass, Butterworth of order 2 forwards and backwards: emreo.reg.own.band_filter."""
    return signal.sosfiltfilt(signal.butter(2, band, 'bandpass', fs=fs, output='sos'), np.asarray(x, np.float64), padlen=150)


def detrender(n=WIN):
    """Matrix that removes the least-squares line from every row of a (.., n) array:  x @ M  (emreo.reg.own.detrender)."""
    A = np.stack([np.ones(n), np.linspace(-1, 1, n)], 1); return np.eye(n) - A @ np.linalg.solve(A.T @ A, A.T)


def noise_scale(x, spans, hop=HOP):
    """x: a 1-kHz recording; spans: [(a, b)] in samples. Windows [ref - PRE, ref + POST) at ref = a, a + hop, .. < b, detrended.
    -> (dict(scale, robust_sd, artefacts, windows, hop_ms), the windows that were kept); the numbers are in the units of x."""
    ref = np.concatenate([np.arange(a, b, hop) for a, b in spans]); ref = ref[(ref >= PRE) & (ref + POST <= len(x))]
    W = x[(ref - PRE)[:, None] + np.arange(WIN)[None, :]] @ detrender()
    r = 1.4826 * np.median(np.abs(W - np.median(W))); bad = np.abs(W).max(1) > 8 * r; good = W[~bad]
    return dict(scale=float(good.std()) if len(good) else float('nan'), robust_sd=float(r), artefacts=float(bad.mean()), windows=int(len(ref)), hop_ms=int(hop)), good


def shares(W):
    """Share of the power of detrended windows in SHARE_BANDS: Hann window, 512-point FFT, mean over windows (own1/checks.py)."""
    P = (np.abs(np.fft.rfft(W * np.hanning(W.shape[1]), 512, axis=1)) ** 2).mean(0); f = np.fft.rfftfreq(512, 1e-3); tot = P.sum()
    return [float(P[(f >= a) & ((f < b) if b else True)].sum() / tot) if tot > 0 else 0.0 for a, b in SHARE_BANDS]


def median_psd(x, fs, spans, nper):
    """Welch spectrum, median over the segments of all spans: scipy.signal.welch(window='hann', average='median') for one span.
    -> f, P (full scale^2 / Hz; the level of the noise), R (the plain median, which is right for a steady line), number of segments."""
    st = np.concatenate([np.arange(a, b - nper + 1, nper // 2) for a, b in spans if b - a >= nper])
    if len(st) > MAXSEG:
        st = st[np.round(np.linspace(0, len(st) - 1, MAXSEG)).astype(int)]
    w = signal.get_window('hann', nper); sc = 1.0 / (fs * (w ** 2).sum()); S = np.empty((len(st), nper // 2 + 1), np.float32)
    for i, s in enumerate(st):
        seg = x[s:s + nper]; p = np.abs(np.fft.rfft((seg - seg.mean()) * w)) ** 2 * sc
        p[1:(-1 if nper % 2 == 0 else None)] *= 2; S[i] = p
    k = len(st); j = 2.0 * np.arange(1, (k - 1) // 2 + 1); bias = 1 + np.sum(1 / (j + 1) - 1 / j)        # median of an exponential variable
    R = np.median(S, 0).astype(np.float64); return np.fft.rfftfreq(nper, 1 / fs), R / bias, R, k


def band_rms(f, P, a, b=None):
    m = (f >= a) & ((f < b) if b is not None else True); return float(np.sqrt(P[m].sum() * (f[1] - f[0])))


def local_floor(P):
    """Median of the bins around every bin: +-5 % of the frequency, at least +-10 bins."""
    n = len(P); out = np.empty(n)
    for i in range(n):
        h = max(10, int(0.05 * i)); out[i] = np.median(P[max(1, i - h):min(n, i + h + 1)]) if i else P[0]
    return out


def find_lines(f, P, R, lo=5.0, min_db=LINE_DB, top=8, hi=None):
    """Narrow lines above lo Hz: peaks of the plain-median spectrum R that stand min_db above the noise level around them.
    -> [dict(hz, above_db, rms)] by height (the `top` highest), the excess (dB) of every bin, and the bins that belong to a line
    (the 5 bins of a Hann peak). rms: the line's own RMS (its 5 bins minus the floor)."""
    fl = local_floor(P); ex = 10 * np.log10(np.maximum(R, 1e-300) / np.maximum(fl, 1e-300)); ex[fl <= 0] = 0.0; df = f[1] - f[0]
    bias = R.sum() / P.sum() if P.sum() > 0 else 1.0                      # R = bias * P: the noise level in the units of the plain median
    pk, _ = signal.find_peaks(np.where((f >= lo) & ((f <= hi) if hi else True), ex, 0.0), height=min_db, distance=3); out = []; tone = np.zeros(len(f), bool)
    for i in pk:
        tone[max(1, i - 2):i + 3] = True
    for i in pk[np.argsort(-ex[pk])][:top]:
        s = slice(max(1, i - 2), i + 3); out.append(dict(hz=float(f[i]), above_db=float(ex[i]), rms=float(np.sqrt(max(0.0, (R[s] - bias * fl[s]).sum() * df)))))
    return out, ex, tone


def quietest(f, P, lo, hi, width=QUIET_HZ):
    """The `width` Hz inside [lo, hi) with the lowest mean density -> (start, end, mean density)."""
    df = f[1] - f[0]; nb = max(1, int(round(width / df))); i0, i1 = int(np.searchsorted(f, lo)), int(np.searchsorted(f, hi))
    c = np.concatenate([[0.0], np.cumsum(P[i0:i1])]); m = (c[nb:] - c[:-nb]) / nb; j = int(np.argmin(m)); return float(f[i0 + j]), float(f[i0 + j] + nb * df), float(m[j])


def per_second(y, spans, fs):
    """SD of every whole second inside the spans -> (start times in s, SD)."""
    t, v = [], []
    for a, b in spans:
        k = (b - a) // fs
        if k:
            seg = y[a:a + k * fs].reshape(k, fs); t.append(a / fs + np.arange(k)); v.append(seg.std(1))
    return (np.concatenate(t), np.concatenate(v)) if t else (np.zeros(0), np.zeros(0))


def spread(v):
    return dict(zip(('min', 'p10', 'median', 'p90', 'max'), (float(q) for q in np.percentile(v, [0, 10, 50, 90, 100])))) if len(v) else {}


def db(v):
    return float(20 * np.log10(max(v, 1e-12)))


def analyse(path, spans_s=None, channel=0):
    """Everything about one channel of one file. Levels are in mFS unless the key says otherwise. -> (result, arrays for the figure)."""
    X, fs, bits = read_wav(path)
    if not 0 <= channel < X.shape[1]:
        raise SystemExit(f'{path}: 只有 {X.shape[1]} 个通道')
    if fs < 1000:
        raise SystemExit(f'{path}: 采样率 {fs} Hz 低于 1 kHz')
    x = X[:, channel]; n = len(x); dur = n / fs; spans_s = [(float(a), min(float(b), dur)) for a, b in (spans_s or [(0.0, dur)])]
    if any(not 0 <= a < b for a, b in spans_s) or min(b - a for a, b in spans_s) < 2.0:
        raise SystemExit(f'{path}: 每一段至少要 2 秒，并且在录音之内（录音长 {dur:.2f} s）')
    sp = [(int(round(a * fs)), min(n, int(round(b * fs)))) for a, b in spans_s]; sp1 = [(int(round(a * 1000)), int(round(b * 1000))) for a, b in spans_s]
    xs = np.concatenate([x[a:b] for a, b in sp]); top = 1 - 2.0 ** (1 - bits)
    res = dict(file=os.path.basename(path), rate=fs, bits=bits, channels=int(X.shape[1]), channel=int(channel), seconds=dur, spans_s=spans_s, analysed_s=len(xs) / fs,
               dc=1e3 * float(xs.mean()), peak=1e3 * float(np.abs(xs).max()), peak_dbfs=db(float(np.abs(xs).max())), clipped=int(((xs <= -1) | (xs >= top)).sum()),
               sd_all=1e3 * float(xs.std()), quant=1e3 * 2.0 ** (1 - bits) / math.sqrt(12))

    # the noise scale of section 36
    x1 = to_1k(x, fs); total = sum(b - a for a, b in sp1); hop = HOP * max(1, math.ceil(total / HOP / MAXWIN)); res['scale'] = {}; y_main = None
    for name, band in PASS.items():
        y = x1 if band is None else band_filter(x1, band); r, W = noise_scale(y, sp1, hop)
        res['scale'][name] = dict(scale=1e3 * r['scale'], robust_sd=1e3 * r['robust_sd'], artefacts=r['artefacts'], windows=r['windows'], hop_ms=r['hop_ms'])
        if band is None:
            res['shares'] = dict(bands_hz=SHARE_BANDS, share=shares(W) if len(W) else [0.0] * len(SHARE_BANDS))
        if name == MAIN:
            y_main = y

    # the spectrum
    nper = fs if max(b - a for a, b in sp) >= 4 * fs else max(b - a for a, b in sp) // 4
    f, P, R, k = median_psd(x, fs, sp, nper); nyq = fs / 2; lines, ex, tone = find_lines(f, P, R)
    P = np.where(tone, R, P)                                              # a steady line is read from the plain median, the noise from the corrected one
    res['spectrum'] = dict(resolution_hz=float(f[1]), segments=int(k), total=1e3 * band_rms(f, P, 1), total_dbfs=db(band_rms(f, P, 1)),
                           bands=[dict(lo=a, hi=(b or nyq), rms=1e3 * band_rms(f, P, a, b), dbfs=db(band_rms(f, P, a, b)),
                                       density_dbfs_hz=db(band_rms(f, P, a, b) / math.sqrt((b or nyq) - a))) for a, b in BANDS if a < nyq and (b or nyq) <= nyq],
                           lines=[dict(hz=l['hz'], above_db=l['above_db'], rms=1e3 * l['rms']) for l in lines],
                           mains={str(h): float(ex[(f >= h - 1.5 * f[1]) & (f <= h + 1.5 * f[1])].max()) for h in (50, 60)})
    e = np.geomspace(1, nyq, 97); c = np.sqrt(e[:-1] * e[1:]); keep = [((f >= a) & (f < b)).any() for a, b in zip(e[:-1], e[1:])]
    res['spectrum']['psd'] = dict(hz=[float(v) for v, g in zip(c, keep) if g],                                # 1/6-octave means, mFS per root Hz
                                  asd=[1e3 * float(np.sqrt(P[(f >= a) & (f < b)].mean())) for (a, b), g in zip(zip(e[:-1], e[1:]), keep) if g])

    # the EMREO band at 0.25 Hz: steady lines, and the quietest part of the band
    lo, hi = PASS[MAIN]; a0, b0, q = quietest(f, P, lo, hi); res['fine'] = dict(band=MAIN, quiet=dict(lo=a0, hi=b0, density=1e3 * math.sqrt(q), whole_band=1e3 * math.sqrt(q * (hi - lo))))
    if sum(max(0, (b - a - FINE_N) // (FINE_N // 2) + 1) for a, b in sp1) >= 5:
        f2, P2, R2, k2 = median_psd(x1, 1000, sp1, FINE_N); l2, _, t2 = find_lines(f2, P2, R2, lo=FINE_HZ[0], min_db=FINE_DB, top=12, hi=FINE_HZ[1]); m2 = (f2 >= lo) & (f2 < hi)
        res['fine'].update(resolution_hz=float(f2[1]), segments=int(k2), lines=[dict(hz=l['hz'], above_db=l['above_db'], rms=1e3 * l['rms']) for l in l2],
                           lines_in_band=1e3 * math.sqrt(sum(l['rms'] ** 2 for l in l2 if lo <= l['hz'] < hi)), band_total=1e3 * float(np.sqrt(np.where(t2, R2, P2)[m2].sum() * f2[1])))

    # every second
    t, v = per_second(y_main, sp1, 1000); tw, vw = per_second(x, sp, fs); v, vw = 1e3 * v, 1e3 * vw; med = float(np.median(v)) if len(v) else 0.0
    loud = [dict(t=float(a), level=float(b)) for a, b in zip(t, v) if b > OUT_X * med]
    res['seconds_main'] = dict(band=MAIN, **spread(v), loud=loud); res['seconds_wide'] = spread(vw)
    return res, dict(f=f, asd=1e3 * np.sqrt(P), t=t, v=v)


def report(r, limit=None):
    """Print one result; -> True if the limit is met (or there is none)."""
    p = print; s = r['scale']; sp = r['spectrum']; m = s[MAIN]['scale']
    p(f"\n{r['file']}")
    p(f"  {r['rate']} Hz，{r['bits']} 位，{r['channels']} 个通道（分析第 {r['channel']} 个），长 {r['seconds']:.2f} s；分析 "
      + '、'.join(f'{a:.2f}–{b:.2f} s' for a, b in r['spans_s']) + f"（共 {r['analysed_s']:.2f} s）")
    p(f"  直流偏置 {r['dc']:+.3f} mFS；最大绝对值 {r['peak']:.2f} mFS（{r['peak_dbfs']:.1f} dBFS）；削波 {r['clipped']} 个采样；全部数据的 SD {r['sd_all']:.3f} mFS（含瞬态）")
    p("\n  噪声尺度（第 36 节的量法：1 kHz，150 ms 窗口去线性趋势，每 %d ms 一个，去掉伪迹窗口后的 SD）" % s[MAIN]['hop_ms'])
    p('    %-10s %10s %12s %10s %22s' % ('', '噪声尺度', '稳健 SD', '伪迹窗口', '第一份录音（任务中）'))
    for k in PASS:
        p('    %-10s %8.3f mFS %8.3f mFS %9.2f%% %18.2f mFS' % (NAME[k], s[k]['scale'], s[k]['robust_sd'], 100 * s[k]['artefacts'], REF['first'][k]))
    p('    窗口里的能量（不带通）：' + '，'.join(('%g–%g Hz %.1f%%' % (a, b, 100 * q)) if b else ('%g Hz 以上 %.1f%%' % (a, 100 * q)) for (a, b), q in zip(r['shares']['bands_hz'], r['shares']['share'])))
    p(f"\n  频谱（{sp['segments']} 段的中位数谱，分辨率 {sp['resolution_hz']:g} Hz；一次敲击或动作不会抬高它）")
    p('    %-18s %12s %10s %16s' % ('频段', 'RMS', 'dBFS', '平均密度 dBFS/Hz'))
    for b in sp['bands']:
        p('    %-18s %8.4f mFS %10.1f %16.1f' % ('%g–%g Hz' % (b['lo'], b['hi']), b['rms'], b['dbfs'], b['density_dbfs_hz']))
    p('    %-18s %8.4f mFS %10.1f' % ('1 Hz 以上合计', sp['total'], sp['total_dbfs']))
    p(f"    {r['bits']} 位量化噪声的理论值 {r['quant']:.4f} mFS（{db(r['quant'] / 1e3):.1f} dBFS）；实测合计是它的 {sp['total'] / r['quant']:.0f} 倍")
    if sp['lines']:
        p('    窄带谱线（高出邻近底噪 %g dB 以上）：' % LINE_DB + '，'.join('%.1f Hz +%.0f dB（%.4f mFS）' % (l['hz'], l['above_db'], l['rms']) for l in sp['lines']))
    else:
        p('    窄带谱线：没有高出邻近底噪 %g dB 的' % LINE_DB)
    p('    工频：' + '，'.join('%s Hz 比邻近 %+.1f dB' % (h, v) for h, v in sp['mains'].items()))
    fi = r['fine']; qu = fi['quiet']
    p(f"\n  {NAME[MAIN]} 里面（EMREO 所在的频段）")
    if 'lines' in fi:
        p(f"    稳定的窄带谱线（{fi['segments']} 段 4 秒，分辨率 {fi['resolution_hz']:g} Hz，{FINE_HZ[0]:g}–{FINE_HZ[1]:g} Hz 里高出邻近 {FINE_DB:g} dB 以上）："
          + ('，'.join('%.2f Hz +%.0f dB（%.3f mFS）' % (l['hz'], l['above_db'], l['rms']) for l in fi['lines']) if fi['lines'] else '没有'))
        p(f"    其中落在 {NAME[MAIN]} 之内的合计 {fi['lines_in_band']:.3f} mFS；整个频段 {fi['band_total']:.3f} mFS")
    else:
        p('    录音太短，没有做 0.25 Hz 的谱线检查')
    p(f"    最安静的 {QUIET_HZ:g} Hz 是 {qu['lo']:g}–{qu['hi']:g} Hz，密度 {qu['density']:.4f} mFS/√Hz；整个频段都这么安静的话是 {qu['whole_band']:.3f} mFS（设备自身底噪的上限估计，前提是它在频段内是平的）")
    q = r['seconds_main']
    if q.get('median') is not None:
        p(f"\n  每秒的 {NAME[MAIN]} 噪声（mFS）：最小 {q['min']:.3f}，10% {q['p10']:.3f}，中位数 {q['median']:.3f}，90% {q['p90']:.3f}，最大 {q['max']:.3f}")
        p('    超过中位数 %g 倍的秒：' % OUT_X + ('，'.join('%g s（%.2f）' % (l['t'], l['level']) for l in q['loud'][:12]) + ('……' if len(q['loud']) > 12 else '') if q['loud'] else '没有'))
    if m > 0:
        e = REF['emreo_pp_mfs']
        p(f"\n  和 EMREO 的大小比（README 第 36 节的估计，不是校准）：18° 的峰峰值约 {e[18]} mFS，是这份录音 {NAME[MAIN]} 噪声尺度的 {e[18] / m:.2f} 倍；"
          f"9° 约 {e[9]} mFS，{e[9] / m:.2f} 倍。公开数据里这个比值是 {REF['public_pp_over_scale']}（每人平均波形，中位数）。")
    warn = [w for c, w in ((r['clipped'] > 0, f"有 {r['clipped']} 个采样削波"), (r['analysed_s'] < 10, '分析的录音不到 10 秒，数字不稳'),
                           (bool(q.get('loud')), '有比平时响得多的秒，见上；要量安静时的底噪可以用 --span 把它们排除')) if c]
    for w in warn:
        p('  注意：' + w)
    if limit is None:
        return True
    ok = m <= limit; p(f"\n  判定：{NAME[MAIN]} 噪声尺度 {m:.3f} mFS，上限 {limit:g} mFS：{'通过' if ok else '不通过'}"); return ok


def figure(r, a, out):
    """Spectrum and the level of every second -> a PNG."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    plain = FuncFormatter(lambda v, _: f'{v / 1000:g}K' if v >= 10000 else f'{v:g}')        # 0.001 .. 1000, 10K: no exponents
    BLUE, INK, MUTED, GRID, AXIS, BAND = '#257de0', '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#f1f1f1'
    plt.rcParams.update({'font.family': ['Hiragino Sans GB', 'Arial Unicode MS', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 11})
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 7.6), dpi=110, gridspec_kw=dict(height_ratios=[3, 2], hspace=0.42))
    for z in (ax, bx):
        z.grid(True, which='major', color=GRID, lw=1); z.set_axisbelow(True); z.tick_params(colors=MUTED, length=0)
        for k, s in z.spines.items():
            s.set_visible(k in ('left', 'bottom')); s.set_color(AXIS)
    f, y = a['f'][1:], a['asd'][1:]; ok = y > 0; nyq = r['rate'] / 2; qd = r['quant'] / math.sqrt(nyq); lo, hi = PASS[MAIN]
    ax.axvspan(lo, hi, color=BAND, lw=0); ax.loglog(f[ok], y[ok], color=BLUE, lw=1.2)
    ax.axhline(qd, color=MUTED, lw=1.5, ls=(0, (6, 4))); ax.set_xlim(1, nyq)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plain); axis.set_minor_formatter(NullFormatter())
    if ok.any():
        ax.set_ylim(min(qd, y[ok].min()) / 2, y[ok].max() * 2.5)
    ax.text(math.sqrt(lo * hi), 0.97, f'{NAME[MAIN]}', transform=ax.get_xaxis_transform(), ha='center', va='top', color=MUTED, fontsize=10)
    ax.text(nyq * 0.92, qd * 1.25, f"{r['bits']} 位量化噪声", ha='right', va='bottom', color=MUTED, fontsize=10)
    ax.set_xlabel('频率（Hz）', color=MUTED); ax.set_ylabel('mFS / √Hz', color=MUTED)
    ax.set_title(f"幅度谱密度（{r['spectrum']['segments']} 段一秒录音的中位数谱）", loc='left', color=INK, fontsize=12)
    t, v = a['t'], a['v']; med = r['seconds_main'].get('median', 0.0)
    bx.plot(t, v, color=BLUE, lw=2, marker='o', ms=5, mec='white', mew=1)
    if len(v) and med > 0:
        bx.axhline(med, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        bx.text(1.0, med, f' 中位数 {med:.2f}', transform=bx.get_yaxis_transform(), ha='left', va='center', color=MUTED, fontsize=10, clip_on=False)
        if v.max() > 3 * med:
            bx.set_yscale('log'); bx.yaxis.set_major_formatter(plain); bx.yaxis.set_minor_formatter(plain)
        else:
            bx.set_ylim(0, v.max() * 1.15)
    bx.set_xlabel('时间（s）', color=MUTED); bx.set_ylabel('mFS', color=MUTED); bx.set_title(f'每秒的 {NAME[MAIN]} 噪声（SD）', loc='left', color=INK, fontsize=12)
    fig.suptitle(f"{r['file']}：{NAME[MAIN]} 噪声尺度 {r['scale'][MAIN]['scale']:.2f} mFS，不带通 {r['scale']['none']['scale']:.2f} mFS", x=0.065, y=0.975, ha='left', color=INK, fontsize=13)
    fig.subplots_adjust(left=0.085, right=0.9, top=0.89, bottom=0.08); fig.savefig(out); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='wav-noise', description='一份 WAV 录音的底噪：第 36 节的噪声尺度、频谱、谱线、逐秒变化（单位 mFS = 满量程的千分之一）')
    ap.add_argument('files', nargs='+', help='WAV 文件（整数 PCM）')
    ap.add_argument('--span', nargs=2, type=float, action='append', metavar=('START', 'END'), help='只分析这一段（秒），可以给多次')
    ap.add_argument('--channel', type=int, default=0, help='多通道文件里分析哪一个通道（从 0 数）')
    ap.add_argument('--fig', help='把频谱和逐秒变化画成 PNG（多个文件时在文件名后加序号）')
    ap.add_argument('--json', help='把全部数字写成 JSON')
    ap.add_argument('--limit', type=float, help=f'{MAIN} Hz 噪声尺度的上限（mFS）；超过时退出码为 1。不给就只测量、不判定')
    a = ap.parse_args(argv); out, ok = [], True
    for i, path in enumerate(a.files):
        r, arr = analyse(path, a.span, a.channel); out.append(r); ok = report(r, a.limit) and ok
        if a.fig:
            base, ext = os.path.splitext(a.fig); fp = a.fig if len(a.files) == 1 else f'{base}_{i + 1}{ext or ".png"}'
            figure(r, arr, fp); print(f'  图：{fp}')
    if a.json:
        json.dump(out if len(out) > 1 else out[0], open(a.json, 'w'), ensure_ascii=False, indent=1); print(f'\n数字：{a.json}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
