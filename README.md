# emreo-inear-noise

Noise-floor test for WAV recordings made with an in-ear microphone. It was written for work on the eye-movement-related
eardrum oscillation (EMREO, about 30–35 Hz), so it looks mainly at the 20–50 Hz band: how large the noise is there and
what it is made of.

The microphone is not calibrated, so every level is a share of full scale: 1 mFS = 1/1000 of full scale.

## Files

| File | What it does |
|---|---|
| `emreo/reg/wavnoise.py` | The noise test for one or more recordings: noise scale (no band-pass, 20–70 Hz, 20–50 Hz), spectrum, narrow lines, level of every second, and a pass / fail against a limit that you give |
| `work/results/wavnoise/spectrogram.py` | Time-frequency figure (10–90 Hz) of several recordings, with the signal-to-noise ratio of each in dB |
| `work/results/wavnoise/compare.py` | Fine spectra (0.25 Hz) of several recordings side by side, and the noise that is left after the steady lines are notched out |
| `work/results/wavnoise/line_freqs.py` | Exact frequency and size of each steady line, to see whether the lines move between recordings |
| `work/results/wavnoise/lines_check.py` | Whether a line follows the mains frequency, and whether the barometer of the device sees it too |
| `work/results/wavnoise/line_history.py` | Whether the lines listed at the top of the file are present in each recording of a list |
| `work/results/wavnoise/body_noise.py` | Splits the noise of a recording made in a real ear into bursts, the part that follows the heartbeat, and the continuous rest |
| `tests/test_wavnoise.py` | Tests of `wavnoise.py` on synthetic signals whose answer is known |

The docstring at the top of each file gives its arguments, its method and the criteria it uses.

## Use

```bash
pip install -r requirements.txt
```

Noise test of one recording, leaving out the first second, with a figure and the numbers as JSON:

```bash
python emreo/reg/wavnoise.py recording.wav --span 1 60 --fig noise.png --json noise.json
```

Time-frequency figure and signal-to-noise ratio of two recordings (`name=file.wav`, optionally `=start,end` in seconds
for the part that the noise is measured on):

```bash
python work/results/wavnoise/spectrogram.py figure.png "box=box.wav" "ear=ear.wav=20,300"
```

Tests:

```bash
pytest
```

## Notes

- The signal-to-noise ratio is `20 log10(EMREO peak-to-peak / 20–50 Hz noise scale)`. The EMREO size is an estimate for
  this device (0.28 mFS at 9°, 0.57 mFS at 18°), not a measurement.
- "Section 36" in the comments is a section of the lab notes of the project this code comes from. Those notes are not in
  this repository; the docstring of `wavnoise.py` describes the method.
- The folders are the same as in that project, because the scripts find `wavnoise.py` by its relative path. One test
  compares `wavnoise.py` with a module of that project and is skipped here.
- Most printed reports and figure labels are in Chinese. The figures ask for the fonts Hiragino Sans GB or Arial Unicode MS.
- No recordings are included, and `.gitignore` keeps `*.wav` and `*.csv` out.
