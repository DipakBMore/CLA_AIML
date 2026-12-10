# ML Learning Studio

An interactive course on AI and machine learning, with a beginner introduction, theory, quizzes,
Python exercises that run in the browser, and narrated videos for each topic.

## What is included

| Path | What it is |
|---|---|
| `index.html` | The whole studio: pages, quizzes, simulations and in-browser Python. Open this file. |
| `videos/` | Narrated lesson videos (`computers.mp4`, `python.mp4`, `pydata.mp4`, `cleaning.mp4`, `linear_regression.mp4`). |
| `scripts/lecture_video.py` | Builds the linear regression lecture video (scenes, narration, encoding). |
| `scripts/stage0_videos.py` | Builds the four Stage 0 videos. |
| `scripts/make_lr_video.py` | The first, silent linear regression video. |
| `scripts/stage1_videos.py` | Builds the six Stage 1 videos. |
| `scripts/matrix_video.py`, `scripts/build_math_videos.py` | The matrices video and the worked-example scenes added to all math videos. |
| `scripts/voicestats.py` | Measures pitch, pace and pauses of a WAV file (used to match the narration voice). |
| `start-studio.bat`, `start-studio.sh` | Start a local web server and open the studio. |

## Quick start

1. Keep `index.html` and the `videos` folder side by side, exactly as downloaded.
2. Double-click `index.html`. Videos and quizzes work this way.
3. For the most reliable setup, double-click `start-studio.bat` (Windows) or run `./start-studio.sh`
   (macOS/Linux). This needs Python 3 and then opens http://localhost:8000/index.html.

The Python exercises load Python (Pyodide) and NumPy/pandas from the internet on first use,
so an internet connection is needed for "Run code" the first time.

## If a video does not play

- Check that `videos/computers.mp4` (and the other videos) sit in a folder called `videos` next to `index.html`.
- Use the local server (step 3 above) if the file still does not load.
- Any modern browser (Chrome, Edge, Firefox) plays these MP4 files.

## Rebuilding the videos

Requirements: Python 3.10+, `numpy`, `matplotlib`, `scikit-learn`, `ffmpeg` on the PATH,
`kokoro-onnx`, and the Kokoro model files (`kokoro-v1.0.int8.onnx` and `voices-v1.0.bin`).
The model files are not included because of their size. Put them in one folder and set
`KOKORO_DIR` at the top of `scripts/lecture_video.py` to that folder.

```
python scripts/stage0_videos.py full computers   # or python, pydata, cleaning
python scripts/stage1_videos.py full linalg      # or calc, prob, dist, stats, optim
python scripts/lecture_video.py full             # linear regression lecture
```

Videos are written to the path set in each script. Update `OUT`, `FINAL` and `VID` to your own folders.
The scripts were written in a Linux sandbox, so the default paths are placeholders.

## Course status

Version 1.2

- Stage 0 (Foundations): computer literacy and Git, Python, NumPy/pandas/Matplotlib, data cleaning. Complete, with videos.
- Stage 1 (Mathematics): linear algebra, calculus, probability, common distributions, statistics, optimisation basics. Complete, with videos.
- Linear regression: complete, with simulation, quiz, code and lecture video.
- Stages 2–3 topics: introductions are in place; full modules are planned.

Version history: 1.0 (Stage 0 and linear regression), 1.1 (studio icon, GitHub Pages workflow), 1.2 (Stage 1), 1.3 (Matrices in detail with an operations simulation; worked examples with solutions in every math video), 1.4 (matrix simulation for any size from 1×1 to 4×4, with 14 operations: add, subtract, scalar, entrywise product, transpose, multiply, Kronecker product, determinant with steps, inverse, trace, power, solve, rank and properties).

## Content standard for math videos

Every mathematics video includes at least one worked example: a problem on screen, the steps
shown one at a time, and the final answer, so learners can follow the calculation.
Scripts for new math videos should follow this pattern (see `scripts/build_math_videos.py`).
