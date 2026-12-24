"""emreo.reg.wavnoise: the noise-floor measures on signals whose answer is known."""
import json, math, os
import numpy as np
from scipy import signal
from emreo.reg import wavnoise as wn

FS = 50000


def write(path, x, fs=FS, bits=16):
    """x in units of full scale, (n,) or (n, channels) -> an integer-PCM WAV file."""
    import wave
    x = np.asarray(x, float); nc = 1 if x.ndim == 1 else x.shape[1]; v = np.clip(np.round(x * 2 ** (bits - 1)), -2 ** (bits - 1), 2 ** (bits - 1) - 1).astype(np.int64).reshape(-1)
    raw = v.astype('<i2').tobytes() if bits == 16 else v.astype('<i4').view(np.uint8).reshape(-1, 4)[:, :3].tobytes() if bits == 24 else v.astype('<i4').tobytes()
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(nc); w.setsampwidth(bits // 8); w.setframerate(fs); w.writeframes(raw)
    return str(path)


def white(sd_mfs, seconds, seed=0, fs=FS):
    return np.random.default_rng(seed).normal(0, sd_mfs * 1e-3, int(seconds * fs))


def test_read_wav_bits_and_channels(tmp_path):
    rng = np.random.default_rng(1); x = rng.uniform(-0.9, 0.9, (4000, 2))
    for bits in (16, 24, 32):
        y, fs, b = wn.read_wav(write(tmp_path / f'a{bits}.wav', x, 8000, bits))
        assert (fs, b, y.shape) == (8000, bits, x.shape) and np.abs(y - x).max() <= 0.5001 * 2.0 ** (1 - bits)      # half a step
    y, _, _ = wn.read_wav(write(tmp_path / 'ends.wav', np.array([-1.0, 1.0, 0.0, -0.5]), 8000, 24))
    assert y[0, 0] == -1 and y[1, 0] == 1 - 2.0 ** -23 and y[2, 0] == 0 and y[3, 0] == -0.5


def test_filters_and_windows_are_those_of_section_36():
    import importlib.util, pytest
    if importlib.util.find_spec('emreo.reg.own') is None:                      # wavnoise.py used without the rest of the project
        pytest.skip('emreo.reg.own is not in this checkout')
    from emreo.reg import own
    assert (wn.PRE, wn.WIN) == (own.PRE, own.WIN) and np.abs(wn.detrender() - own.detrender()).max() < 1e-6
    x = np.random.default_rng(2).normal(0, 1, 5000)
    for name, band in wn.PASS.items():
        if band:
            assert band in own.BAND.values() and np.abs(wn.band_filter(x, band) - own.band_filter(x, band=band)).max() < 1e-5
    assert np.array_equal(wn.to_1k(np.arange(5000.0), 50000), signal.resample_poly(np.arange(5000.0), 1, 50))            # as own1/align.py


def test_noise_scale_definition():
    rng = np.random.default_rng(3); x = rng.normal(0, 2.0, 20000); r, W = wn.noise_scale(x, [(0, 20000)])
    ref = np.arange(0, 20000, 5); ref = ref[(ref >= 50) & (ref + 100 <= 20000)]; assert r['windows'] == len(ref) == len(W) and r['artefacts'] == 0
    assert abs(r['scale'] / (2.0 * math.sqrt(148 / 150)) - 1) < 0.02 and abs(r['robust_sd'] / r['scale'] - 1) < 0.03     # a line takes 2 of 150 degrees of freedom
    assert abs(wn.noise_scale(3 * x, [(0, 20000)])[0]['scale'] / r['scale'] - 3) < 1e-9
    assert wn.noise_scale(5.0 + 0.01 * np.arange(20000), [(0, 20000)])[0]['scale'] < 1e-9                                  # a line has no noise
    y = x.copy(); y[10000] = 500.0; q, _ = wn.noise_scale(y, [(0, 20000)])
    assert round(q['artefacts'] * q['windows']) == 30 and abs(q['scale'] / r['scale'] - 1) < 0.01                          # the 30 windows that hold the spike are dropped
    a, _ = wn.noise_scale(x, [(2000, 4000), (9000, 12000)]); assert a['windows'] == 400 + 600


def test_median_psd_is_scipy_welch():
    fs = 2000; x = np.random.default_rng(4).normal(0, 1, 20 * fs); f, P, R, k = wn.median_psd(x, fs, [(0, len(x))], fs)
    f0, P0 = signal.welch(x, fs, 'hann', nperseg=fs, noverlap=fs // 2, detrend='constant', average='median')
    assert k == 39 and np.array_equal(f, f0) and np.allclose(P, P0, rtol=1e-4) and abs(R[5] / P[5] - math.log(2)) < 0.03
    assert abs(wn.band_rms(f, P, 1) - 1) < 0.03                                                                            # unit noise: the spectrum sums to its variance


def test_white_noise_has_the_levels_it_should(tmp_path):
    r, a = wn.analyse(write(tmp_path / 'w.wav', white(1.0, 20)))
    assert (r['rate'], r['bits'], r['clipped']) == (FS, 16, 0) and abs(r['seconds'] - 20) < 1e-9 and abs(r['sd_all'] - 1) < 0.01
    assert abs(r['spectrum']['total'] - 1) < 0.03 and abs(r['quant'] - 1e3 * 2 / 65536 / math.sqrt(12)) < 1e-12
    b = {(v['lo'], v['hi']): v['rms'] for v in r['spectrum']['bands']}
    assert abs(b[20, 50] / math.sqrt(30 / 25000) - 1) < 0.10 and abs(b[10000, 25000] / math.sqrt(15000 / 25000) - 1) < 0.03
    assert abs(r['scale']['none']['scale'] / (math.sqrt(1 / 50) * math.sqrt(148 / 150)) - 1) < 0.06                        # 1 kHz keeps 1/50 of the power
    assert r['scale']['20-50']['scale'] < r['scale']['20-70']['scale'] < r['scale']['none']['scale']
    assert max(v['artefacts'] for v in r['scale'].values()) < 0.005 and not r['spectrum']['lines'] and not r['seconds_main']['loud']
    assert abs(sum(r['shares']['share']) - 1) < 1e-9 and r['shares']['share'][-1] > 0.8 and len(a['f']) == FS // 2 + 1


def test_a_tone_is_found_with_its_amplitude(tmp_path):
    t = np.arange(20 * FS) / FS; x = white(0.2, 20, 5) + 2e-3 * np.sin(2 * np.pi * 35 * t) + 0.5e-3 * np.sin(2 * np.pi * 60 * t)
    r, _ = wn.analyse(write(tmp_path / 't.wav', x)); L = r['spectrum']['lines']
    assert [round(l['hz']) for l in L] == [35, 60] and abs(L[0]['rms'] / (2 / math.sqrt(2)) - 1) < 0.05 and abs(L[1]['rms'] / (0.5 / math.sqrt(2)) - 1) < 0.05
    b = {(v['lo'], v['hi']): v['rms'] for v in r['spectrum']['bands']}; assert abs(b[20, 50] / (2 / math.sqrt(2)) - 1) < 0.05       # not 1.6 dB too high
    assert r['spectrum']['mains']['60'] > 20 and r['spectrum']['mains']['50'] < 3


def test_lines_inside_the_emreo_band_and_its_quietest_part(tmp_path):
    t = np.arange(24 * FS) / FS; w = white(1.0, 24, 10); flat = math.sqrt(30 / 25000)                                      # 20-50 Hz of the white noise, mFS
    r0, _ = wn.analyse(write(tmp_path / 'n.wav', w)); f0 = r0['fine']; q = f0['quiet']
    assert f0['lines'] == [] and f0['lines_in_band'] == 0 and abs(f0['band_total'] / flat - 1) < 0.10 and f0['resolution_hz'] == 0.25
    assert 20 <= q['lo'] and q['hi'] <= 50 and abs(q['hi'] - q['lo'] - 5) < 1e-9 and 0.75 < q['whole_band'] / flat < 1.02       # the quietest of flat noise reads a little low
    x = w + 1e-4 * np.sqrt(2) * (np.sin(2 * np.pi * 33.25 * t) + 0.5 * np.sin(2 * np.pi * 36.5 * t) + np.sin(2 * np.pi * 61.0 * t))
    r1, _ = wn.analyse(write(tmp_path / 'l.wav', x)); f1 = r1['fine']; L = {l['hz']: l['rms'] for l in f1['lines']}
    assert sorted(L) == [33.25, 36.5, 61.0] and abs(L[33.25] / 0.1 - 1) < 0.08 and abs(L[36.5] / 0.05 - 1) < 0.12 and abs(L[61.0] / 0.1 - 1) < 0.08
    assert abs(f1['lines_in_band'] / math.hypot(0.1, 0.05) - 1) < 0.08 and abs(f1['band_total'] / math.sqrt(flat ** 2 + 0.1 ** 2 + 0.05 ** 2) - 1) < 0.08
    assert 0.75 < f1['quiet']['whole_band'] / flat < 1.02 and not (f1['quiet']['lo'] <= 33.25 < f1['quiet']['hi'])               # the lines do not move the quiet part
    short, _ = wn.analyse(write(tmp_path / 'short8.wav', white(1.0, 8, 11))); assert 'lines' not in short['fine'] and 'quiet' in short['fine'] and wn.report(short)
    f = np.arange(0, 101.0); P = np.ones(101); P[30:35] = 0.25; assert wn.quietest(f, P, 20, 50) == (30.0, 35.0, 0.25)


def test_a_click_does_not_set_the_floor(tmp_path):
    x = white(1.0, 20, 6); y = x.copy(); y[7 * FS + 20000:7 * FS + 21000] += 0.3                                           # 20 ms at 300 mFS in second 7
    r0, _ = wn.analyse(write(tmp_path / 'q.wav', x)); r1, _ = wn.analyse(write(tmp_path / 'c.wav', y))
    assert r1['sd_all'] > 5 * r0['sd_all'] and [l['t'] for l in r1['seconds_main']['loud']] == [7.0] and r1['scale']['20-50']['artefacts'] > 0
    assert abs(r1['spectrum']['total'] / r0['spectrum']['total'] - 1) < 0.03
    for k in wn.PASS:
        assert abs(r1['scale'][k]['scale'] / r0['scale'][k]['scale'] - 1) < 0.05


def test_spans_pick_the_part_that_is_analysed(tmp_path):
    p = write(tmp_path / 's.wav', np.concatenate([white(4.0, 10, 7), white(1.0, 10, 8)]))
    whole, _ = wn.analyse(p); late, _ = wn.analyse(p, [(10, 20)]); two, _ = wn.analyse(p, [(10.5, 14), (16, 30)])            # an end beyond the file is cut
    assert abs(late['spectrum']['total'] - 1) < 0.04 and abs(two['spectrum']['total'] - 1) < 0.04 and whole['spectrum']['total'] > 1.5
    assert abs(late['analysed_s'] - 10) < 1e-9 and abs(two['analysed_s'] - 7.5) < 1e-9 and two['spans_s'][1] == (16.0, 20.0)
    assert abs(late['scale']['none']['scale'] / (math.sqrt(1 / 50) * math.sqrt(148 / 150)) - 1) < 0.06


def test_silence_and_short_files(tmp_path):
    import pytest
    r, a = wn.analyse(write(tmp_path / 'z.wav', np.zeros(5 * FS))); assert r['scale']['20-50']['scale'] == 0 and r['spectrum']['total'] == 0 and wn.report(r)
    with pytest.raises(SystemExit):
        wn.analyse(write(tmp_path / 'short.wav', np.zeros(FS)))
    (tmp_path / 'bad.wav').write_bytes(b'not a wav file')
    with pytest.raises(SystemExit):
        wn.analyse(str(tmp_path / 'bad.wav'))
    with pytest.raises(SystemExit):
        wn.analyse(str(tmp_path / 'not_there.wav'))


def test_command_limit_json_and_figure(tmp_path, capsys):
    import importlib.util
    if importlib.util.find_spec('emreo.__main__') is None:                     # wavnoise.py used without the rest of the project:
        main = lambda a: wn.main(a[1:])                                        # python emreo/reg/wavnoise.py ...
    else:                                                                      # python -m emreo wav-noise ...
        from emreo.__main__ import main
    p = write(tmp_path / 'm.wav', white(1.0, 12, 9)); j, g = str(tmp_path / 'm.json'), str(tmp_path / 'm.png')
    assert main(['wav-noise', p, '--json', j, '--fig', g]) == 0 and os.path.getsize(g) > 10000
    r = json.load(open(j)); s = r['scale']['20-50']['scale']; assert 0.02 < s < 0.05 and 'spectrum' in r and len(r['spectrum']['psd']['hz']) == len(r['spectrum']['psd']['asd'])
    assert main(['wav-noise', p, '--limit', str(2 * s)]) == 0 and main(['wav-noise', p, '--limit', str(0.5 * s)]) == 1
    out = capsys.readouterr().out; assert '通过' in out and '不通过' in out and 'mFS' in out
