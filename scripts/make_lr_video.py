import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

W, H, FPS = 1280, 720, 30
OUT = "/tmp/claude-0/-home-claude/b8ab2f83-f331-5791-b9ee-9ec2808144f5/scratchpad/lr_video"
BG, FG, ACC, ACC2, MUTED, GOOD = "#0f172a", "#e2e8f0", "#38bdf8", "#f472b6", "#94a3b8", "#4ade80"


def base_fig(fig):
    fig.clf()
    fig.set_facecolor(BG)


def style_ax(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def ftext(fig, x, y, s, size=22, color=FG, weight="normal", ha="left", family=None):
    return fig.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha,
                    va="center", family=family)


def fade(t, t0, t1):
    return float(np.clip((t - t0) / (t1 - t0), 0, 1))


# ---------------- Scene 1: title ----------------
def scene_title(fig):
    base_fig(fig)
    N = 6 * FPS
    a = ftext(fig, 0.5, 0.58, "Linear Regression", size=60, weight="bold", ha="center")
    b = ftext(fig, 0.5, 0.44, "Theory  ·  Simulation  ·  Code  ·  Real data", size=26, color=ACC, ha="center")
    c = ftext(fig, 0.5, 0.30, "Predict a number from another number, and measure how good the prediction is",
              size=20, color=MUTED, ha="center")

    def upd(i):
        t = i / FPS
        a.set_alpha(fade(t, 0, 1))
        b.set_alpha(fade(t, 1, 2))
        c.set_alpha(fade(t, 2, 3))
    return N, upd


# ---------------- Scene 2: intuition ----------------
def scene_intuition(fig):
    base_fig(fig)
    N = 12 * FPS
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(1, 10, 30))
    y = 40 + 5 * x + rng.normal(0, 6, 30)
    b1, b0 = np.polyfit(x, y, 1)
    ax = fig.add_axes([0.07, 0.14, 0.58, 0.74]); style_ax(ax)
    ax.set_xlim(0, 11); ax.set_ylim(20, 110)
    ax.set_xlabel("Hours studied (x)", fontsize=15)
    ax.set_ylabel("Exam score (y)", fontsize=15)
    pts = ax.scatter(x, y, s=70, color=ACC, zorder=3)
    line, = ax.plot([], [], color=ACC2, lw=3, zorder=4)
    res = [ax.plot([xi, xi], [yi, b0 + b1 * xi], color=MUTED, lw=1.6, ls="--")[0] for xi, yi in zip(x, y)]
    t1 = ftext(fig, 0.70, 0.74, "Each dot is one student.", size=22)
    t2 = ftext(fig, 0.70, 0.60, "Regression finds the straight line\nthat predicts score from hours.", size=21)
    t3 = ftext(fig, 0.70, 0.40, "Residual = actual score − predicted score\n(the dashed gaps).", size=21, color=MUTED)
    t4 = ftext(fig, 0.70, 0.22, "Best line = smallest total squared gap.", size=21, color=GOOD)
    xs = np.linspace(0.5, 10.5, 200)

    def upd(i):
        t = i / FPS
        pts.set_alpha(fade(t, 0, 1.5))
        m = xs <= 0.5 + fade(t, 2, 5) * 10
        line.set_data(xs[m], b0 + b1 * xs[m])
        for r in res:
            r.set_visible(t >= 5)
        t1.set_alpha(fade(t, 0.5, 1.5))
        t2.set_alpha(fade(t, 2, 3))
        t3.set_alpha(fade(t, 5.5, 6.5))
        t4.set_alpha(fade(t, 8, 9))
    return N, upd


# ---------------- Scene 3: equations ----------------
def scene_equations(fig):
    base_fig(fig)
    N = 12 * FPS
    ftext(fig, 0.5, 0.92, "The model and the objective", size=34, weight="bold", ha="center")
    lines = [
        r"Model:                 $\hat{y} = b_0 + b_1\, x$",
        r"Error for one point:   $e_i = y_i - \hat{y}_i$",
        r"Loss to minimise:      $L(b_0,b_1)=\sum_{i}\,(y_i-\hat{y}_i)^2$",
        r"Slope (OLS):           $b_1=\dfrac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sum_i (x_i-\bar{x})^2}$",
        r"Intercept (OLS):       $b_0=\bar{y}-b_1\,\bar{x}$",
    ]
    objs = [ftext(fig, 0.08, 0.74 - k * 0.13, s, size=28) for k, s in enumerate(lines)]
    note = ftext(fig, 0.08, 0.10,
                 "Least squares = choose b0 and b1 so the sum of squared errors is as small as possible.",
                 size=20, color=GOOD)

    def upd(i):
        t = i / FPS
        for k, o in enumerate(objs):
            o.set_alpha(fade(t, 0.5 + 1.6 * k, 1.3 + 1.6 * k))
        note.set_alpha(fade(t, 9, 10))
    return N, upd


# ---------------- Scene 4: gradient descent simulation ----------------
def scene_gd(fig):
    base_fig(fig)
    N = 30 * FPS
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 10, 100)
    y = 3 * x + 4 + rng.normal(0, 2, 100)
    lr, steps = 0.025, 300
    b0, b1 = 0.0, 0.0
    path = [(b0, b1)]
    for _ in range(steps):
        e = y - (b0 + b1 * x)
        b0, b1 = b0 + lr * 2 * e.mean(), b1 + lr * 2 * np.mean(x * e)
        path.append((b0, b1))
    path = np.array(path)
    xb, yb = x.mean(), y.mean()
    B1 = np.sum((x - xb) * (y - yb)) / np.sum((x - xb) ** 2)
    B0 = yb - B1 * xb

    g0 = np.linspace(-2, 8, 140)
    g1 = np.linspace(0, 6, 140)
    G0, G1 = np.meshgrid(g0, g1)
    Z = np.mean((y - G0[..., None] - G1[..., None] * x) ** 2, axis=2)

    ax1 = fig.add_axes([0.06, 0.22, 0.42, 0.58]); style_ax(ax1)
    ax1.scatter(x, y, s=22, color=ACC, alpha=0.85)
    xs = np.array([0.0, 10.0])
    ax1.plot(xs, 3 * xs + 4, color=MUTED, ls=":", lw=2)
    cur, = ax1.plot([], [], color=ACC2, lw=3)
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 40)
    ax1.set_xlabel("x"); ax1.set_ylabel("y")
    ax1.set_title("Data and current line (dotted = truth)", fontsize=14)

    ax2 = fig.add_axes([0.57, 0.22, 0.38, 0.58]); style_ax(ax2)
    ax2.contourf(G0, G1, np.log10(Z), levels=25, cmap="viridis")
    ax2.scatter([B0], [B1], marker="*", s=260, color=GOOD, zorder=5)
    trail, = ax2.plot([], [], color=ACC2, lw=2.5)
    dot, = ax2.plot([], [], "o", color=ACC2, ms=9)
    ax2.set_xlabel("b0 (intercept)"); ax2.set_ylabel("b1 (slope)")
    ax2.set_title("Loss surface (log scale), star = OLS optimum", fontsize=14)

    ftext(fig, 0.5, 0.94, "Simulation: gradient descent walks downhill to the best line",
          size=28, weight="bold", ha="center")
    ftext(fig, 0.5, 0.885, "Update rule:  b ← b − α·∇L      α = 0.025 (learning rate)",
          size=18, color=ACC, ha="center")
    info = ftext(fig, 0.06, 0.08, "", size=17, family="monospace")
    concl = ftext(fig, 0.5, 0.03, "", size=18, color=GOOD, ha="center")

    def upd(i):
        t = i / FPS
        k = int(np.clip(t / 18.0, 0, 1) * steps)
        b0k, b1k = path[k]
        cur.set_data(xs, b0k + b1k * xs)
        trail.set_data(path[:k + 1, 0], path[:k + 1, 1])
        dot.set_data([b0k], [b1k])
        mse = np.mean((y - b0k - b1k * x) ** 2)
        info.set_text(f"step {k:3d}   b0={b0k:6.3f}   b1={b1k:6.3f}   MSE={mse:7.3f}")
        concl.set_text(f"Converged to the OLS answer (b0={B0:.2f}, b1={B1:.2f})" if t > 18 else "")
    return N, upd


# ---------------- Scene 5: noise ----------------
def scene_noise(fig):
    base_fig(fig)
    N = 12 * FPS
    ftext(fig, 0.5, 0.92, "Noise changes how much you can trust the line", size=30, weight="bold", ha="center")
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 40)
    eps = rng.standard_normal(40)
    panels = []
    for k, s in enumerate([0.5, 3, 8]):
        y = 3 * x + 4 + s * eps
        b1, b0 = np.polyfit(x, y, 1)
        r2 = 1 - np.sum((y - (b0 + b1 * x)) ** 2) / np.sum((y - y.mean()) ** 2)
        left = 0.05 + k * 0.32
        ax = fig.add_axes([left, 0.24, 0.27, 0.58]); style_ax(ax)
        ax.scatter(x, y, s=28, color=ACC)
        xs = np.array([0.0, 10.0])
        ax.plot(xs, b0 + b1 * xs, color=ACC2, lw=2.5)
        ax.set_xlim(0, 10); ax.set_ylim(-25, 70)
        ax.set_title(f"noise σ = {s}", fontsize=16)
        cap = ftext(fig, left + 0.135, 0.15, f"slope = {b1:.2f}    R² = {r2:.2f}",
                    size=17, color=GOOD, ha="center")
        ax.set_visible(False)
        cap.set_alpha(0)
        panels.append((ax, cap))
    bottom = ftext(fig, 0.5, 0.07,
                   "More noise: the same true line is harder to recover and R² drops.",
                   size=19, color=MUTED, ha="center")

    def upd(i):
        t = i / FPS
        for k, (ax, cap) in enumerate(panels):
            t0 = 1 + k * 2.5
            ax.set_visible(t >= t0)
            cap.set_alpha(fade(t, t0, t0 + 1))
        bottom.set_alpha(fade(t, 9, 10))
    return N, upd


# ---------------- Scene 6: code from scratch ----------------
CODE = [
    "import numpy as np",
    "",
    "rng = np.random.default_rng(42)",
    "x = rng.uniform(0, 10, 100)",
    "y = 3 * x + 4 + rng.normal(0, 2, 100)  # truth: 3, 4",
    "",
    "# 1) Closed-form ordinary least squares",
    "x_bar, y_bar = x.mean(), y.mean()",
    "b1 = np.sum((x - x_bar) * (y - y_bar)) / np.sum((x - x_bar) ** 2)",
    "b0 = y_bar - b1 * x_bar",
    "",
    "# 2) Gradient descent on the mean squared error",
    "b0_gd, b1_gd, lr = 0.0, 0.0, 0.025",
    "for _ in range(300):",
    "    e = y - (b0_gd + b1_gd * x)",
    "    b0_gd += lr * 2 * e.mean()",
    "    b1_gd += lr * 2 * np.mean(x * e)",
    "",
    "print(f\"OLS: intercept={b0:.3f}  slope={b1:.3f}\")",
    "print(f\"GD : intercept={b0_gd:.3f}  slope={b1_gd:.3f}\")",
]


def scene_code(fig):
    base_fig(fig)
    N = 20 * FPS
    # compute the same numbers the printed code produces
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 10, 100)
    y = 3 * x + 4 + rng.normal(0, 2, 100)
    x_bar, y_bar = x.mean(), y.mean()
    b1 = np.sum((x - x_bar) * (y - y_bar)) / np.sum((x - x_bar) ** 2)
    b0 = y_bar - b1 * x_bar
    b0_gd, b1_gd, lr = 0.0, 0.0, 0.025
    for _ in range(300):
        e = y - (b0_gd + b1_gd * x)
        b0_gd += lr * 2 * e.mean()
        b1_gd += lr * 2 * np.mean(x * e)

    ftext(fig, 0.5, 0.93, "From scratch in NumPy: two routes, one line", size=28, weight="bold", ha="center")
    code_objs = []
    for k, line in enumerate(CODE):
        color = MUTED if line.strip().startswith("#") else FG
        code_objs.append(ftext(fig, 0.04, 0.85 - k * 0.028, line, size=14, color=color, family="monospace"))
    out1 = ftext(fig, 0.04, 0.16, f"OLS: intercept={b0:.3f}  slope={b1:.3f}", size=15,
                 color=GOOD, family="monospace")
    out2 = ftext(fig, 0.04, 0.11, f"GD : intercept={b0_gd:.3f}  slope={b1_gd:.3f}", size=15,
                 color=GOOD, family="monospace")
    bullets = [
        ftext(fig, 0.71, 0.70, "Closed form: one formula\ngives the exact minimum.", size=17),
        ftext(fig, 0.71, 0.52, "Gradient descent: repeat\nsmall steps downhill.", size=17),
        ftext(fig, 0.71, 0.36, "Same answer,\ntwo routes.", size=17, color=GOOD),
        ftext(fig, 0.71, 0.20, "Closed form when it exists;\ngradient descent when not.", size=17, color=MUTED),
    ]
    bullet_t = [13, 14.5, 16, 17.2]

    def upd(i):
        t = i / FPS
        for k, o in enumerate(code_objs):
            o.set_alpha(1.0 if t >= 0.5 + k * 0.4 else 0.0)
        out1.set_alpha(fade(t, 11.5, 12.2))
        out2.set_alpha(fade(t, 12.2, 12.9))
        for b, t0 in zip(bullets, bullet_t):
            b.set_alpha(fade(t, t0, t0 + 0.8))
    return N, upd


# ---------------- Scene 7: real data ----------------
CODE_REAL = [
    "from sklearn.datasets import load_diabetes",
    "from sklearn.linear_model import LinearRegression",
    "from sklearn.model_selection import train_test_split",
    "from sklearn.metrics import r2_score",
    "",
    "X, y = load_diabetes(return_X_y=True, as_frame=True)",
    "Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)",
    "model = LinearRegression().fit(Xtr, ytr)",
    "print(r2_score(yte, model.predict(Xte)))",
]


def scene_real(fig):
    base_fig(fig)
    N = 30 * FPS
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    m1 = LinearRegression().fit(Xtr[["bmi"]], ytr)
    r2_1 = r2_score(yte, m1.predict(Xte[["bmi"]]))
    m2 = LinearRegression().fit(Xtr, ytr)
    p2 = m2.predict(Xte)
    r2_2 = r2_score(yte, p2)
    rmse2 = np.sqrt(mean_squared_error(yte, p2))
    order = np.argsort(np.abs(m2.coef_))
    names = np.array(X.columns)[order]
    coefs = m2.coef_[order]

    title = ftext(fig, 0.5, 0.93, "Real data: diabetes progression, 442 patients (bundled with scikit-learn)",
                  size=24, weight="bold", ha="center")

    ax1 = fig.add_axes([0.07, 0.22, 0.40, 0.60]); style_ax(ax1)
    bmi = X["bmi"].values
    ax1.scatter(bmi, y.values, s=18, color=ACC, alpha=0.8)
    xs = np.linspace(bmi.min(), bmi.max(), 50)
    line1, = ax1.plot(xs, m1.intercept_ + m1.coef_[0] * xs, color=ACC2, lw=3)
    ax1.set_xlabel("BMI (standardised)"); ax1.set_ylabel("Disease progression")
    ax1.set_title("One feature: BMI", fontsize=15)

    ax2 = fig.add_axes([0.60, 0.22, 0.36, 0.60]); style_ax(ax2)
    bars = ax2.barh(names, np.zeros(len(names)),
                    color=[ACC if c > 0 else ACC2 for c in coefs])
    lim = max(abs(coefs)) * 1.15
    ax2.set_xlim(-lim, lim)
    ax2.axvline(0, color=MUTED, lw=1)
    ax2.set_title("All 10 features: coefficients", fontsize=15)
    ax2.tick_params(axis="y", labelsize=12)

    res1 = ftext(fig, 0.07, 0.13, f"One feature (BMI): test R² = {r2_1:.2f}", size=20, color=GOOD)
    res2 = ftext(fig, 0.60, 0.13, f"All 10 features: test R² = {r2_2:.2f}", size=20, color=GOOD)
    res3 = ftext(fig, 0.60, 0.085, f"RMSE = {rmse2:.1f} (typical error, in target units)", size=15, color=FG)
    hint = ftext(fig, 0.60, 0.04, "Bars = coefficients (features scaled)",
                 size=14, color=MUTED)

    code_objs = []
    for k, line in enumerate(CODE_REAL):
        code_objs.append(ftext(fig, 0.06, 0.84 - k * 0.05, line, size=16, family="monospace"))
    code_out = ftext(fig, 0.06, 0.84 - len(CODE_REAL) * 0.05 - 0.02,
                     f"{r2_2:.4f}", size=16, color=GOOD, family="monospace")

    def upd(i):
        t = i / FPS
        in_code = 8 <= t < 16
        ax1.set_visible(not in_code)
        ax2.set_visible(t >= 16)
        line1.set_alpha(fade(t, 3, 3.8))
        for k, o in enumerate(code_objs):
            o.set_alpha(1.0 if (in_code and t >= 8 + 0.5 * k) else 0.0)
        code_out.set_alpha(fade(t, 14, 14.6) if in_code else 0.0)
        if t < 8:
            res1.set_alpha(fade(t, 5, 5.8))
        elif t < 16:
            res1.set_alpha(0.0)
        else:
            res1.set_alpha(fade(t, 16, 16.5))
        f = fade(t, 17, 21)
        for b, c in zip(bars, coefs):
            b.set_width(c * f)
        res2.set_alpha(fade(t, 21, 21.6) if t >= 16 else 0.0)
        res3.set_alpha(fade(t, 22, 22.8) if t >= 16 else 0.0)
        hint.set_alpha(fade(t, 22, 22.8) if t >= 16 else 0.0)
    return N, upd


# ---------------- Scene 8: metrics & assumptions ----------------
def scene_metrics(fig):
    base_fig(fig)
    N = 12 * FPS
    ftext(fig, 0.5, 0.92, "How good is the line? Metrics and assumptions", size=30, weight="bold", ha="center")
    left = [
        ("Metrics", ACC, 26),
        ("R²: share of variance explained (1 = perfect, 0 = no better than the mean)", FG, 19),
        ("RMSE: typical size of an error, in the target's units", FG, 19),
        ("MAE: average absolute error, less sensitive to outliers", FG, 19),
    ]
    right = [
        ("Assumptions to check", ACC, 26),
        ("Linear relationship between x and y", FG, 19),
        ("Independent errors (no pattern over time or order)", FG, 19),
        ("Roughly constant error spread across x", FG, 19),
        ("Errors roughly normal; no extreme outliers", FG, 19),
        ("Features not strongly correlated with each other", FG, 19),
    ]
    objs = []
    for k, (s, c, sz) in enumerate(left):
        objs.append((ftext(fig, 0.05, 0.80 - k * 0.11, s, size=sz, color=c, weight="bold" if sz == 26 else "normal"), 0.5 + k * 1.2))
    for k, (s, c, sz) in enumerate(right):
        objs.append((ftext(fig, 0.55, 0.80 - k * 0.11, s, size=sz, color=c, weight="bold" if sz == 26 else "normal"), 0.5 + k * 1.2))
    final = ftext(fig, 0.5, 0.10,
                  "Always plot residuals: they should look like random scatter around zero.",
                  size=20, color=GOOD, ha="center")

    def upd(i):
        t = i / FPS
        for o, t0 in objs:
            o.set_alpha(fade(t, t0, t0 + 0.8))
        final.set_alpha(fade(t, 9, 10))
    return N, upd


# ---------------- Scene 9: recap ----------------
def scene_recap(fig):
    base_fig(fig)
    N = 8 * FPS
    ftext(fig, 0.5, 0.90, "What you learned", size=34, weight="bold", ha="center")
    items = [
        "Linear regression fits y ≈ b0 + b1·x by minimising squared error.",
        "The closed form (OLS) gives the exact answer; gradient descent reaches it iteratively.",
        "Noise and sample size decide how reliable the fitted line is.",
        "On real data, judge R² on a held-out test set, not on the training data.",
        "Inspect residuals: they should look like random scatter around zero.",
        "Next: multiple regression, Ridge/Lasso regularisation, polynomial features.",
    ]
    objs = [ftext(fig, 0.08, 0.76 - k * 0.11, "•  " + s, size=21) for k, s in enumerate(items)]

    def upd(i):
        t = i / FPS
        for k, o in enumerate(objs):
            o.set_alpha(fade(t, 0.4 + 0.9 * k, 1.2 + 0.9 * k))
    return N, upd


SCENES = [
    ("s1_title", scene_title),
    ("s2_intuition", scene_intuition),
    ("s3_equations", scene_equations),
    ("s4_gradient_descent", scene_gd),
    ("s5_noise", scene_noise),
    ("s6_code_scratch", scene_code),
    ("s7_real_data", scene_real),
    ("s8_metrics", scene_metrics),
    ("s9_recap", scene_recap),
]


def main():
    mode = sys.argv[1]
    only = sys.argv[2:]
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    names = []
    for name, fn in SCENES:
        if only and name not in only:
            continue
        n, upd = fn(fig)
        if mode == "preview":
            for frac in (0.3, 0.99):
                i = int(frac * (n - 1))
                upd(i)
                fig.savefig(os.path.join(OUT, f"prev_{name}_{i}.png"), dpi=100, facecolor=BG)
            continue
        final = os.path.join(OUT, name + ".mp4")
        part = os.path.join(OUT, name + ".part.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", part]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(n):
            upd(i)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(np.ascontiguousarray(buf).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit(f"ffmpeg failed on {name}")
        os.replace(part, final)
        names.append(name)
        print("done", name, flush=True)
    if mode == "full" and not only:
        with open(os.path.join(OUT, "concat.txt"), "w") as f:
            for name, _ in SCENES:
                f.write(f"file '{os.path.join(OUT, name + '.mp4')}'\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", os.path.join(OUT, "concat.txt"), "-c", "copy",
                        "/home/claude/linear_regression_course.mp4"], check=True)
        print("final written", flush=True)


if __name__ == "__main__":
    main()
