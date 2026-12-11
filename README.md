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

Version 1.9

- Stage 0 (Foundations): computer literacy and Git, Python, NumPy/pandas/Matplotlib, data cleaning. Complete, with videos.
- Interactive simulation for every ready topic (Git, Python, pandas, cleaning, vectors, calculus, probability, distributions, statistics, gradient descent).
- Release 1.9 adds: eigenvalues and eigenvectors, entropy and cross-entropy (Stage 1); class imbalance, baselines and learning curves (Stage 2). It also adds new sections to linear algebra (projections and least squares), probability (expectation and variance), common distributions (Bernoulli), optimisation (mini-batch gradient descent), statistics (covariance and the Central Limit Theorem), evaluation metrics (ROC, AUC, MAE, RMSE, R²) and cross-validation (time-based splitting), each with a short extra video.
- Stage 1 (Mathematics): linear algebra, calculus, probability, common distributions, statistics, optimisation basics. Complete, with videos.
- Linear regression: complete, with simulation, quiz, code and lecture video.
- Stage 2 (Core ML concepts): what machine learning is, the ML workflow, bias and variance, cross-validation and tuning, evaluation metrics, feature engineering, data leakage. Complete, with videos, simulations and real-time views.
- Stage 3 (Supervised learning): linear regression is complete; the other topics are planned.

Version history: 1.0 (Stage 0 and linear regression), 1.1 (studio icon, GitHub Pages workflow), 1.2 (Stage 1), 1.3 (Matrices in detail with an operations simulation; worked examples with solutions in every math video), 1.4 (matrix simulation for any size from 1×1 to 4×4, with 14 operations: add, subtract, scalar, entrywise product, transpose, multiply, Kronecker product, determinant with steps, inverse, trace, power, solve, rank and properties). 1.9: four new topics and seven extensions to the mathematics and Stage 2 lessons (see the status section). 1.8: Stage 2 (seven topics, each with a narrated video, a simulation, a real-time view, a quiz and a runnable Python example). 1.7: the matrix picture ("What A does to space") works for any number of rows and columns and follows the sizes you choose in the matrix simulation. 1.6: a real-time view for every ready topic (animated, updates by itself), and a live morph of the matrix picture from the identity to A. 1.5: every ready topic has a PDF-style explanation (definition, notation, types, step-by-step numeric examples, traps, real-world uses, what comes next, with matrices and vectors in bracket form) and an interactive simulation.

## Content standard for math videos

Every mathematics video includes at least one worked example: a problem on screen, the steps
shown one at a time, and the final answer, so learners can follow the calculation.
Scripts for new math videos should follow this pattern (see `scripts/build_math_videos.py`).

## Content standard for all topics

Every topic in the studio follows the same structure, modelled on the reference matrix PDF:

1. Definition and purpose, in plain words.
2. Notation, with matrices and vectors shown in bracket form and equations displayed.
3. A types or variants table where the topic has them.
4. Step-by-step worked examples with real numbers and the answer at each step.
5. Common traps and mistakes.
6. Real-world uses.
7. What comes next.

Every topic also includes an interactive simulation the learner can change (sliders, buttons, or
step-through runs) that shows the result update, and a real-time view: an animated canvas that
runs on its own, so the idea moves rather than sitting as a picture. New topics must follow this standard, and math
topics must also include a video with worked examples (see the math video standard above).
