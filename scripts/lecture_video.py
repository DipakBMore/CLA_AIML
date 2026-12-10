import os, sys, subprocess, wave, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")
W, H, FPS, SR, PAUSE = 1280, 720, 30, 22050, 0.6
OUT = "/tmp/claude-0/-home-claude/b8ab2f83-f331-5791-b9ee-9ec2808144f5/scratchpad/lecture"
FINAL = "/home/claude/linear_regression_lecture.mp4"
VOICE = "en-us+f3"
BG, FG, ACC, ACC2, MUTED, GOOD, WARN = "#0f172a", "#e2e8f0", "#38bdf8", "#f472b6", "#94a3b8", "#4ade80", "#fbbf24"


# ---------------- helpers ----------------
def base(fig):
    fig.clf()
    fig.set_facecolor(BG)


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def axes(fig, rect, xl="", yl="", title="", visible=False):
    ax = fig.add_axes(rect)
    style(ax)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    if title:
        ax.set_title(title, fontsize=15)
    ax.set_visible(visible)
    return ax


def T(fig, x, y, s, size=22, color=FG, weight="normal", ha="left", family=None):
    t = fig.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va="center", family=family)
    t.set_alpha(0.0)
    return t


def rv(art, p, a=0.0, b=0.3):
    art.set_alpha(float(np.clip((p - a) / (b - a), 0, 1)))


def study_data():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(1, 10, 30))
    y = 40 + 5 * x + rng.normal(0, 6, 30)
    b1, b0 = np.polyfit(x, y, 1)
    return x, y, b0, b1


# ---------------- scene builders ----------------
# Each builder returns (stages, narration). stages[k](p) draws segment k with progress p in [0,1].

def b_title(fig):
    base(fig)
    t1 = T(fig, 0.5, 0.62, "Linear Regression", size=60, weight="bold", ha="center")
    t2 = T(fig, 0.5, 0.48, "Intuition  ·  Mathematics  ·  Code  ·  Real data  ·  Diagnostics", size=24, color=ACC, ha="center")
    agenda = [T(fig, 0.5, 0.30 - k * 0.065, s, size=20, color=MUTED, ha="center") for k, s in enumerate([
        "1 Intuition     2 The model     3 Solving for the line     4 Worked example",
        "5 Gradient descent     6 Many inputs     7 Real data     8 Overfitting",
        "9 Metrics and diagnostics     10 Practical cautions     11 Summary"])]

    def s0(p):
        rv(t1, p, 0, 0.4)

    def s1(p):
        rv(t2, p, 0, 0.4)

    def s2(p):
        for k, a in enumerate(agenda):
            rv(a, p, k * 0.3, k * 0.3 + 0.3)

    return [s0, s1, s2], [
        "Welcome. In this lecture we will learn linear regression, one of the most widely used tools in statistics and machine learning.",
        "By the end you will be able to fit a line to data, explain what its slope means, judge whether the model can be trusted, and recognise when its assumptions break.",
        "Here is the plan: intuition, the model, how to solve for the best line, a worked example by hand, gradient descent, several inputs, real data, overfitting, diagnostics, and practical cautions.",
    ]


def b_hook(fig):
    base(fig)
    x, y, b0, b1 = study_data()
    ax = axes(fig, [0.07, 0.14, 0.58, 0.74], "Hours studied (x)", "Exam score (y)")
    ax.set_xlim(0, 11)
    ax.set_ylim(20, 110)
    pts = ax.scatter(x, y, s=70, color=ACC, zorder=3, alpha=0.0)
    ln, = ax.plot([], [], color=ACC2, lw=3, zorder=4)
    q = T(fig, 0.70, 0.62, "Where would you draw\nthe straight line?", size=26, color=WARN)
    msg = T(fig, 0.70, 0.36, "Linear regression finds the one line\nthat predicts the score best.", size=21)
    xs = np.linspace(0.5, 10.5, 200)

    def s0(p):
        ax.set_visible(p > 0)
        pts.set_alpha(float(np.clip(p / 0.5, 0, 1)))

    def s1(p):
        rv(q, p, 0, 0.4)

    def s2(p):
        m = xs <= 0.5 + p * 10
        ln.set_data(xs[m], b0 + b1 * xs[m])
        rv(msg, p, 0.4, 0.9)

    return [s0, s1, s2], [
        "Imagine we recorded how many hours a group of students studied, and their exam scores.",
        "Before any mathematics, take a guess. Where would you draw a straight line through this cloud of points?",
        "Linear regression answers that question precisely. It finds the one line that predicts the score best from the hours studied.",
    ]


def b_residuals(fig):
    base(fig)
    x, y, b0, b1 = study_data()
    ax = axes(fig, [0.07, 0.14, 0.55, 0.74], "Hours studied (x)", "Exam score (y)")
    ax.set_xlim(0, 11)
    ax.set_ylim(20, 110)
    pts = ax.scatter(x, y, s=60, color=ACC, zorder=3, alpha=0.0)
    bad0, bad1 = 60.0, 1.0
    sse_bad = np.sum((y - (bad0 + bad1 * x)) ** 2)
    sse_good = np.sum((y - (b0 + b1 * x)) ** 2)
    xs = np.array([0.5, 10.5])
    ln_bad, = ax.plot(xs, bad0 + bad1 * xs, color=WARN, lw=2.5, alpha=0.0)
    ln_good, = ax.plot(xs, b0 + b1 * xs, color=ACC2, lw=3, alpha=0.0)
    res_bad = [ax.plot([xi, xi], [yi, bad0 + bad1 * xi], color=WARN, lw=1.5, alpha=0.0)[0] for xi, yi in zip(x, y)]
    res_good = [ax.plot([xi, xi], [yi, b0 + b1 * xi], color=ACC2, lw=1.5, alpha=0.0)[0] for xi, yi in zip(x, y)]
    tb = T(fig, 0.66, 0.76, f"Poor line\nsum of squared\nresiduals = {sse_bad:,.0f}", size=20, color=WARN)
    tg = T(fig, 0.66, 0.56, f"Best line (least squares)\nsum of squared\nresiduals = {sse_good:,.0f}", size=20, color=ACC2)
    why = [T(fig, 0.66, y0, s, size=20, color=c) for y0, s, c in zip(
        [0.40, 0.31, 0.22, 0.13],
        ["Why square the residuals?", "1  Signs cannot cancel", "2  Big mistakes count more", "3  Smooth, so calculus finds the minimum"],
        [ACC, FG, FG, FG])]

    def s0(p):
        ax.set_visible(p > 0)
        pts.set_alpha(p)

    def s1(p):
        ln_bad.set_alpha(p)
        for r in res_bad:
            r.set_alpha(p)
        rv(tb, p, 0, 0.4)

    def s2(p):
        ln_bad.set_alpha(1 - p)
        for r in res_bad:
            r.set_alpha(1 - p)
        ln_good.set_alpha(p)
        for r in res_good:
            r.set_alpha(p)
        tb.set_alpha(1 - 0.6 * p)
        rv(tg, p, 0, 0.4)

    def s3(p):
        for k, w in enumerate(why):
            rv(w, p, k * 0.25, k * 0.25 + 0.25)

    return [s0, s1, s2, s3], [
        "Any line gives a prediction for each student. The gap between the actual score and the predicted score is called the residual.",
        "Here is a poor line. Its residuals are large, and the total of their squares is shown on the right.",
        "Now the best line. Its total squared residual is much smaller. The loss we minimise is this sum of squared errors.",
        "We square the residuals for three reasons. Positive and negative gaps cannot cancel, big mistakes are penalised more heavily, and the result is smooth, so calculus can find its minimum.",
    ]


def b_model(fig):
    base(fig)
    ftext = T(fig, 0.08, 0.90, "The model and the formulas", size=34, weight="bold")
    e1 = T(fig, 0.08, 0.76, r"Model:   $\hat{y} = b_0 + b_1\,x$", size=34)
    e2 = T(fig, 0.08, 0.62, r"$b_0$ = intercept: the prediction when $x=0$", size=26)
    e3 = T(fig, 0.08, 0.50, r"$b_1$ = slope: change in $y$ for each unit of $x$", size=26)
    e4 = T(fig, 0.08, 0.34, r"$b_1=\dfrac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sum_i (x_i-\bar{x})^2}$", size=30)
    e5 = T(fig, 0.08, 0.20, r"$b_0=\bar{y}-b_1\,\bar{x}$", size=30)
    e6 = T(fig, 0.08, 0.08, r"Many inputs:  $\hat{y}=b_0+b_1x_1+b_2x_2+\cdots+b_px_p$", size=28)

    def s0(p):
        rv(ftext, p, 0, 0.3)
        rv(e1, p, 0.2, 0.6)

    def s1(p):
        rv(e2, p, 0, 0.4)
        rv(e3, p, 0.4, 0.8)

    def s2(p):
        rv(e4, p, 0, 0.4)

    def s3(p):
        rv(e5, p, 0, 0.4)

    def s4(p):
        rv(e6, p, 0, 0.4)

    return [s0, s1, s2, s3, s4], [
        "The model assumes a straight line: y hat equals b zero plus b one times x. Here y hat is the predicted value.",
        "b zero is the intercept, the prediction when x is zero. b one is the slope: for each extra unit of x, the prediction changes by b one.",
        "Ordinary least squares gives the best slope in closed form. It is the covariance of x and y divided by the variance of x, and the sums in the formula compute exactly that.",
        "The intercept then follows: the mean of y, minus the slope times the mean of x.",
        "With several inputs, the same idea extends to multiple regression, where every feature gets its own coefficient.",
    ]


def b_worked(fig):
    base(fig)
    xs = np.array([1., 2, 3, 4, 5])
    ys = np.array([2., 4, 5, 4, 5])
    xb, yb = xs.mean(), ys.mean()
    dx, dy = xs - xb, ys - yb
    pr, sq = dx * dy, dx ** 2
    B1 = pr.sum() / sq.sum()
    B0 = yb - B1 * xb
    nb1, nb0 = np.polyfit(xs, ys, 1)
    cx = [0.12, 0.27, 0.42, 0.57, 0.73, 0.88]
    heads = ["x", "y", "x − x̄", "y − ȳ", "(x−x̄)(y−ȳ)", "(x−x̄)²"]
    H_ = [T(fig, c, 0.84, h, size=19, color=ACC, weight="bold", ha="center") for c, h in zip(cx, heads)]
    rowsv = [[xs[r], ys[r], dx[r], dy[r], pr[r], sq[r]] for r in range(5)]
    C = [[T(fig, cx[c], 0.74 - r * 0.085, f"{rowsv[r][c] + 0.0:g}", size=20, ha="center") for c in range(6)] for r in range(5)]
    sums = [T(fig, cx[4], 0.31, f"Σ = {pr.sum():g}", size=20, color=GOOD, ha="center"),
            T(fig, cx[5], 0.31, f"Σ = {sq.sum():g}", size=20, color=GOOD, ha="center")]
    mtext = T(fig, 0.12, 0.22, f"x̄ = {xb:g}        ȳ = {yb:g}", size=22, color=GOOD)
    sl = T(fig, 0.12, 0.14, f"b1 = {pr.sum():g} / {sq.sum():g} = {B1:g}", size=22, color=GOOD)
    ic = T(fig, 0.12, 0.06, f"b0 = {yb:g} − {B1:g} × {xb:g} = {B0:g}", size=22, color=GOOD)
    fin = T(fig, 0.55, 0.20, f"Best line:  ŷ = {B0:g} + {B1:g}·x", size=30, color=ACC2)
    chk = T(fig, 0.55, 0.11, f"numpy check: slope {nb1:.2f}, intercept {nb0:.2f}", size=18, color=MUTED)

    def s0(p):
        rv(H_[0], p, 0, 0.3)
        rv(H_[1], p, 0, 0.3)
        for r in range(5):
            for c in (0, 1):
                rv(C[r][c], p, r * 0.1, r * 0.1 + 0.3)

    def s1(p):
        rv(mtext, p, 0, 0.5)

    def s2(p):
        for c in (2, 3):
            rv(H_[c], p, 0, 0.3)
            for r in range(5):
                rv(C[r][c], p, r * 0.1, r * 0.1 + 0.3)

    def s3(p):
        for c in (4, 5):
            rv(H_[c], p, 0, 0.3)
            for r in range(5):
                rv(C[r][c], p, r * 0.1, r * 0.1 + 0.3)
        for s_ in sums:
            rv(s_, p, 0.5, 1.0)

    def s4(p):
        rv(sl, p, 0, 0.5)
        rv(ic, p, 0.5, 1.0)

    def s5(p):
        rv(fin, p, 0, 0.4)
        rv(chk, p, 0.4, 0.9)

    return [s0, s1, s2, s3, s4, s5], [
        "Let us solve a small example by hand. We have five points: x values one to five, and y values two, four, five, four, and five.",
        "First, the means. The average of x is 3, and the average of y is 4.",
        "Next, the deviations. Subtract each mean from each value.",
        "Multiply the two deviations in each row, and square the x deviations. Their sums are 6 and 10.",
        "The slope is the ratio of the two sums: 6 divided by 10, which is 0.6. The intercept is 4 minus 0.6 times 3, which is 2.2.",
        "Let us verify with the computer. The fitted line is y hat equals 2.2 plus 0.6 x. The same answer, so the hand calculation is right.",
    ]


def b_gd(fig):
    base(fig)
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

    title = T(fig, 0.5, 0.93, "Gradient descent: walk downhill to the best line", size=28, weight="bold", ha="center")
    rule = T(fig, 0.5, 0.87, "Update rule:  b ← b − α·∇L      (α = learning rate)", size=18, color=ACC, ha="center")
    info = T(fig, 0.06, 0.09, "", size=17, family="monospace")
    concl = T(fig, 0.5, 0.03, f"Converged to the OLS answer (b0={B0:.2f}, b1={B1:.2f})", size=19, color=GOOD, ha="center")

    ax1 = axes(fig, [0.06, 0.22, 0.42, 0.57], "x", "y", "Data and current line (dotted = truth)")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 40)
    ax1.scatter(x, y, s=22, color=ACC, alpha=0.85)
    xs = np.array([0.0, 10.0])
    ax1.plot(xs, 3 * xs + 4, color=MUTED, ls=":", lw=2)
    cur, = ax1.plot([], [], color=ACC2, lw=3)

    g0 = np.linspace(-2, 8, 140)
    g1 = np.linspace(0, 6, 140)
    G0, G1 = np.meshgrid(g0, g1)
    Z = np.mean((y - G0[..., None] - G1[..., None] * x) ** 2, axis=2)
    ax2 = axes(fig, [0.57, 0.22, 0.38, 0.57], "b0 (intercept)", "b1 (slope)", "Loss surface (log scale), star = optimum")
    ax2.contourf(G0, G1, np.log10(Z), levels=25, cmap="viridis")
    ax2.scatter([B0], [B1], marker="*", s=260, color=GOOD, zorder=5)
    trail, = ax2.plot([], [], color=ACC2, lw=2.5)
    dot, = ax2.plot([], [], "o", color=ACC2, ms=9)

    def set_k(k):
        b0k, b1k = path[k]
        cur.set_data(xs, b0k + b1k * xs)
        trail.set_data(path[:k + 1, 0], path[:k + 1, 1])
        dot.set_data([b0k], [b1k])
        mse = np.mean((y - b0k - b1k * x) ** 2)
        info.set_text(f"step {k:3d}   b0={b0k:6.3f}   b1={b1k:6.3f}   MSE={mse:7.3f}")

    def s0(p):
        ax1.set_visible(p > 0)
        ax2.set_visible(p > 0)
        set_k(0)
        rv(title, p, 0, 0.4)
        rv(rule, p, 0.3, 0.7)

    def s1(p):
        set_k(0)
        info.set_alpha(1.0)

    def s2(p):
        set_k(int(round(p * 120)))
        info.set_alpha(1.0)

    def s3(p):
        set_k(120 + int(round(p * 180)))
        info.set_alpha(1.0)

    def s4(p):
        set_k(steps)
        rv(concl, p, 0, 0.5)

    return [s0, s1, s2, s3, s4], [
        "Sometimes a closed form answer is too costly, or does not exist. Then we use gradient descent.",
        "Start with any guess, here zero for both coefficients. The gradient tells us which direction increases the loss fastest.",
        "We step the opposite way, scaled by the learning rate. This is the walk downhill.",
        "Watch the line settle onto the data while the loss falls on the right.",
        "It reaches the same answer as the formula. Two routes, one optimum.",
    ]


def b_multi(fig):
    base(fig)
    ftext = T(fig, 0.06, 0.92, "Many inputs, and categories", size=30, weight="bold")
    bl = [T(fig, 0.06, y0, s, size=19) for y0, s in zip(
        [0.78, 0.68, 0.58],
        ["•  Area, bedrooms, age and city all affect price.",
         "•  Each coefficient = effect of that input, others fixed.",
         "•  Many inputs, still one least squares fit."])]
    m1 = T(fig, 0.06, 0.42, r"$\hat{\mathbf{y}}=\mathbf{X}\boldsymbol{\beta}$", size=28)
    m2 = T(fig, 0.06, 0.31, r"$\hat{\boldsymbol{\beta}}=(\mathbf{X}^{T}\mathbf{X})^{-1}\mathbf{X}^{T}\mathbf{y}$", size=22)
    cx = [0.62, 0.74, 0.86, 0.96]
    hdr = [T(fig, c, 0.82, h, size=19, color=ACC, weight="bold", ha="center") for c, h in zip(cx, ["City", "Pune", "Mumbai", "Delhi"])]
    rows = [("Pune", [1, 0, 0]), ("Mumbai", [0, 1, 0]), ("Delhi", [0, 0, 1])]
    cells = []
    for r, (name, vals) in enumerate(rows):
        y0 = 0.73 - r * 0.08
        cells.append([T(fig, cx[0], y0, name, size=19, ha="center")] +
                     [T(fig, cx[c + 1], y0, str(v), size=19, ha="center") for c, v in enumerate(vals)])
    drop1 = T(fig, 0.62, 0.44, "Drop one column (here Delhi):", size=20, color=GOOD)
    drop2 = T(fig, 0.62, 0.36, "2 columns remain, no ambiguity.", size=20, color=GOOD)
    mc1 = T(fig, 0.06, 0.20, "If two inputs are near copies, coefficients become unstable.", size=19, color=WARN)
    mc2 = T(fig, 0.06, 0.12, "This is multicollinearity: check feature correlations first.", size=19, color=WARN)

    def s0(p):
        rv(ftext, p, 0, 0.3)
        for k, b in enumerate(bl):
            rv(b, p, k * 0.3, k * 0.3 + 0.3)

    def s1(p):
        rv(m1, p, 0, 0.4)
        rv(m2, p, 0.4, 0.9)

    def s2(p):
        for c in hdr:
            rv(c, p, 0, 0.3)
        for r, row in enumerate(cells):
            for c in row:
                rv(c, p, r * 0.25, r * 0.25 + 0.4)

    def s3(p):
        rv(drop1, p, 0, 0.4)
        rv(drop2, p, 0.4, 0.9)

    def s4(p):
        rv(mc1, p, 0, 0.4)
        rv(mc2, p, 0.4, 0.9)

    return [s0, s1, s2, s3, s4], [
        "Real problems have many inputs, such as area, number of bedrooms, age, and city. Multiple regression gives every input its own coefficient, and each coefficient is its effect holding the others fixed.",
        "Written in matrix form, the prediction is X times beta. The same least squares principle gives the coefficients.",
        "Categorical inputs such as city must become numbers. One-hot encoding creates one column per category: a one where the row belongs to that category, and a zero elsewhere.",
        "Drop one category, for example Delhi. Otherwise the columns add up to the intercept, which makes the model ambiguous. This is the dummy variable trap.",
        "If two inputs are near copies of each other, the coefficients become unstable. This is called multicollinearity. Check feature correlations before you interpret coefficients.",
    ]


def b_real(fig):
    base(fig)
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

    head = T(fig, 0.5, 0.92, "Real data: diabetes progression", size=30, weight="bold", ha="center")
    intro = [T(fig, 0.5, y0, s, size=24, ha="center") for y0, s in zip(
        [0.72, 0.62, 0.52],
        ["442 patients", "10 baseline measurements per patient", "Target: disease progression one year later"])]
    split = [T(fig, 0.5, 0.40, "Training set: 75%  (the model learns here)", size=24, color=ACC, ha="center"),
             T(fig, 0.5, 0.31, "Test set: 25%  (we judge the model here)", size=24, color=GOOD, ha="center")]
    code = [T(fig, 0.5, 0.19, "model = LinearRegression().fit(Xtr, ytr)", size=18, family="monospace", ha="center"),
            T(fig, 0.5, 0.12, "print(r2_score(yte, model.predict(Xte)))", size=18, family="monospace", ha="center")]
    fade_out = intro + split + code

    ax1 = axes(fig, [0.07, 0.22, 0.40, 0.56], "BMI (standardised)", "Disease progression", "One feature: BMI")
    bmi = X["bmi"].values
    ax1.scatter(bmi, y.values, s=18, color=ACC, alpha=0.8)
    xs = np.linspace(bmi.min(), bmi.max(), 50)
    line1, = ax1.plot(xs, m1.intercept_ + m1.coef_[0] * xs, color=ACC2, lw=3, alpha=0.0)
    res1 = T(fig, 0.07, 0.12, f"One feature (BMI): test R² = {r2_1:.2f}", size=20, color=GOOD)

    ax2 = axes(fig, [0.60, 0.22, 0.36, 0.56], "", "", "All 10 features: coefficients")
    bars = ax2.barh(names, np.zeros(len(names)), color=[ACC if c > 0 else ACC2 for c in coefs])
    lim = max(abs(coefs)) * 1.15
    ax2.set_xlim(-lim, lim)
    ax2.axvline(0, color=MUTED, lw=1)
    ax2.tick_params(axis="y", labelsize=12)
    res2 = T(fig, 0.60, 0.12, f"All 10 features: test R² = {r2_2:.2f}", size=20, color=GOOD)
    res3 = T(fig, 0.60, 0.07, f"RMSE = {rmse2:.1f} (typical error, in target units)", size=15)
    note = T(fig, 0.5, 0.02, "Coefficients describe association, holding other features fixed. They are not proof of cause.",
             size=16, color=MUTED, ha="center")

    def s0(p):
        rv(head, p, 0, 0.3)
        for k, t in enumerate(intro):
            rv(t, p, k * 0.3, k * 0.3 + 0.3)

    def s1(p):
        rv(head, 1.0)
        for t in split:
            rv(t, p, 0, 0.4)
        for t in code:
            rv(t, p, 0.4, 1.0)

    def s2(p):
        for t in fade_out:
            t.set_alpha(1 - p)
        ax1.set_visible(True)
        line1.set_alpha(p)
        rv(res1, p, 0.5, 0.9)

    def s3(p):
        ax2.set_visible(True)
        f = float(np.clip(p, 0, 1))
        for b, c in zip(bars, coefs):
            b.set_width(c * f)
        rv(res2, p, 0.3, 0.6)
        rv(res3, p, 0.5, 0.8)

    def s4(p):
        rv(note, p, 0, 0.5)

    return [s0, s1, s2, s3, s4], [
        "Now real data. The diabetes dataset in scikit-learn has 442 patients, ten baseline measurements each, and a disease progression score one year later.",
        "We split the data: about three quarters for training, and one quarter kept aside as a test set. The model learns only from the training part, and we judge it on the test part.",
        f"Using BMI alone, the test R squared is about {r2_1:.2f}. The line captures part of the trend, and much remains unexplained.",
        f"Using all ten features, the test R squared rises to {r2_2:.2f}. Each bar is one coefficient, and the features are scaled so the bar sizes can be compared.",
        "Read coefficients as associations, holding the other features fixed. They describe patterns in the data, not proof of cause.",
    ]


def b_overfit(fig):
    base(fig)
    rng = np.random.default_rng(0)
    xtr = np.sort(rng.uniform(0, 1, 15))
    ytr = np.sin(2 * np.pi * xtr) + rng.normal(0, 0.2, 15)
    xte = np.linspace(0, 1, 100)
    yte = np.sin(2 * np.pi * xte)
    degs = np.arange(1, 10)
    cf, tr_e, te_e = {}, [], []
    for d in degs:
        c = np.polyfit(xtr, ytr, d)
        cf[d] = c
        tr_e.append(np.mean((np.polyval(c, xtr) - ytr) ** 2))
        te_e.append(np.mean((np.polyval(c, xte) - yte) ** 2))
    tr_e, te_e = np.array(tr_e), np.array(te_e)

    title = T(fig, 0.5, 0.93, "Overfitting: more complexity is not always better", size=28, weight="bold", ha="center")
    g = np.linspace(0, 1, 300)
    ax1 = axes(fig, [0.06, 0.14, 0.44, 0.70], "x", "y", "Fits to 15 noisy training points")
    ax1.set_ylim(-3, 3)
    pts = ax1.scatter(xtr, ytr, s=40, color=ACC, zorder=3, alpha=0.0)
    true, = ax1.plot(g, np.sin(2 * np.pi * g), color=MUTED, ls=":", lw=2, alpha=0.0)
    l1, = ax1.plot(g, np.polyval(cf[1], g), color=WARN, lw=2.5, alpha=0.0)
    l3, = ax1.plot(g, np.polyval(cf[3], g), color=GOOD, lw=2.5, alpha=0.0)
    l9, = ax1.plot(g, np.polyval(cf[9], g), color=ACC2, lw=2.5, alpha=0.0)
    ax2 = axes(fig, [0.61, 0.14, 0.35, 0.70], "polynomial degree (complexity)", "mean squared error (log)", "Training vs test error")
    ax2.set_yscale("log")
    ax2.set_xlim(1, 9)
    ax2.set_ylim(min(tr_e.min(), te_e.min()) * 0.5, te_e.max() * 2)
    lt, = ax2.plot([], [], color=GOOD, lw=3, marker="o")
    le, = ax2.plot([], [], color=ACC2, lw=3, marker="o")
    c1 = T(fig, 0.06, 0.07, "Degree 1: underfits, misses the curve", size=19, color=WARN)
    c3 = T(fig, 0.06, 0.07, "Degree 3: a reasonable balance", size=19, color=GOOD)
    c9 = T(fig, 0.06, 0.07, "Degree 9: memorises the noise", size=19, color=ACC2)
    leg = T(fig, 0.61, 0.07, "green = training error     pink = test error", size=17, color=FG)

    def s0(p):
        rv(title, p, 0, 0.4)
        ax1.set_visible(p > 0)
        pts.set_alpha(p)
        true.set_alpha(p)

    def s1(p):
        l1.set_alpha(p)
        rv(c1, p, 0, 0.4)

    def s2(p):
        l1.set_alpha(0.25)
        l3.set_alpha(p)
        c1.set_alpha(1 - p)
        rv(c3, p, 0.3, 0.8)

    def s3(p):
        l3.set_alpha(0.25)
        l9.set_alpha(p)
        c3.set_alpha(1 - p)
        rv(c9, p, 0.3, 0.8)

    def s4(p):
        c9.set_alpha(1 - 0.5 * p)
        ax2.set_visible(True)
        n = max(1, int(round(p * len(degs))))
        lt.set_data(degs[:n], tr_e[:n])
        le.set_data(degs[:n], te_e[:n])
        rv(leg, p, 0, 0.4)

    return [s0, s1, s2, s3, s4], [
        "A model that fits the training data perfectly is not necessarily a good model. Let us see why.",
        "Here the true relation is a smooth curve, and we have only fifteen noisy training points. A straight line, degree one, underfits: it misses the curve.",
        "A degree three polynomial follows the curve reasonably well.",
        "A degree nine polynomial passes almost through every training point, but swings wildly between them. It has memorised the noise.",
        "The error graph shows it: training error keeps falling as complexity grows, while test error falls and then rises. That rise is overfitting.",
    ]


def b_metrics(fig):
    base(fig)
    rng = np.random.default_rng(5)
    xg = rng.uniform(0, 10, 100)
    yg = 2 + 1.5 * xg + rng.normal(0, 2, 100)
    xb = rng.uniform(0, 10, 100)
    yb = 2 + 1.5 * xb + 0.35 * (xb - 5) ** 2 / 2 + rng.normal(0, 1, 100)

    def fit_res(x, y):
        b1, b0 = np.polyfit(x, y, 1)
        pred = b0 + b1 * x
        res = y - pred
        r2 = 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)
        return pred, res, r2

    pg, rg, r2g = fit_res(xg, yg)
    pb, rb, _ = fit_res(xb, yb)
    n = 100
    adj = 1 - (1 - r2g) * (n - 1) / (n - 2)
    rmse = np.sqrt(np.mean(rg ** 2))
    mae = np.mean(np.abs(rg))

    title = T(fig, 0.5, 0.93, "Judging a fitted model", size=30, weight="bold", ha="center")
    m1 = T(fig, 0.05, 0.76, f"R²  = {r2g:.2f}   share of variance explained", size=22)
    m2 = T(fig, 0.05, 0.62, f"RMSE = {rmse:.2f}   typical error, in target units", size=20)
    m3 = T(fig, 0.05, 0.50, f"MAE  = {mae:.2f}   average absolute error", size=20)
    m4 = T(fig, 0.05, 0.38, f"Adjusted R² = {adj:.2f}   penalises extra inputs", size=20)
    axg = axes(fig, [0.50, 0.16, 0.22, 0.58], "fitted value", "residual", "Good: random cloud")
    axb = axes(fig, [0.76, 0.16, 0.22, 0.58], "fitted value", "residual", "Bad: curved pattern")
    sg = axg.scatter(pg, rg, s=22, color=GOOD, alpha=0.0)
    sb = axb.scatter(pb, rb, s=22, color=WARN, alpha=0.0)
    zg = axg.axhline(0, color=MUTED, lw=1, alpha=0.0)
    zb = axb.axhline(0, color=MUTED, lw=1, alpha=0.0)
    cg = T(fig, 0.61, 0.07, "Random around zero: good", size=17, color=GOOD, ha="center")
    cb = T(fig, 0.87, 0.07, "Curve left behind: not linear", size=17, color=WARN, ha="center")

    def s0(p):
        rv(title, p, 0, 0.4)
        rv(m1, p, 0.2, 0.7)

    def s1(p):
        rv(m2, p, 0, 0.4)
        rv(m3, p, 0.3, 0.7)
        rv(m4, p, 0.6, 1.0)

    def s2(p):
        axg.set_visible(p > 0)
        sg.set_alpha(p)
        zg.set_alpha(p)
        rv(cg, p, 0.3, 0.8)

    def s3(p):
        axb.set_visible(p > 0)
        sb.set_alpha(p)
        zb.set_alpha(p)
        rv(cb, p, 0.3, 0.8)

    return [s0, s1, s2, s3], [
        f"Once a model is fitted, we judge it with metrics. R squared is the share of variance explained. Here it is {r2g:.2f}: one is perfect, and zero means no better than predicting the average.",
        "RMSE is the typical size of an error, in the target's own units. MAE is the average absolute error, less sensitive to outliers. Adjusted R squared penalises extra inputs.",
        "Metrics are not enough. Plot the residuals against the fitted values. A good model leaves a random cloud around zero.",
        "A curved pattern means the relation is not linear, and the straight line has missed something. Both patterns break the assumptions.",
    ]


def b_cautions(fig):
    base(fig)
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 10, 20)
    y = 2 * x + 1 + rng.normal(0, 1, 20)
    ox, oy = 9.5, -2.0
    xa = np.append(x, ox)
    ya = np.append(y, oy)
    b1a, b0a = np.polyfit(xa, ya, 1)
    b1c, b0c = np.polyfit(x, y, 1)
    ax = axes(fig, [0.07, 0.14, 0.56, 0.72], "x", "y", "Effect of one outlier")
    ax.set_xlim(0, 15)
    ax.set_ylim(-6, 30)
    pts = ax.scatter(x, y, s=50, color=ACC, zorder=3, alpha=0.0)
    out = ax.scatter([ox], [oy], s=120, color=WARN, zorder=4, alpha=0.0)
    xs = np.array([0.0, 15.0])
    la, = ax.plot(xs, b0a + b1a * xs, color=ACC2, lw=3, alpha=0.0)
    lc, = ax.plot(xs, b0c + b1c * xs, color=GOOD, lw=3, ls="--", alpha=0.0)
    span = ax.axvspan(10, 15, color=WARN, alpha=0.0)
    n1 = T(fig, 0.68, 0.75, "Outlier: one far-off point\npulls the line (pink)", size=20, color=WARN)
    n2 = T(fig, 0.68, 0.58, "Without it, the line is\nthe green dashed one", size=20, color=GOOD)
    n3 = T(fig, 0.68, 0.40, "Beyond the data range (shaded),\nthe straight line is only a guess.", size=20, color=MUTED)
    bul = [T(fig, 0.68, y0, s, size=18) for y0, s in zip(
        [0.74, 0.62, 0.50, 0.38],
        ["Is this value real, or an error?", "Never extrapolate far beyond the data.",
         "Association is not proof of cause.", "Next: Ridge, Lasso, polynomials."])]
    notes = [n1, n2, n3]

    def s0(p):
        ax.set_visible(p > 0)
        pts.set_alpha(p)

    def s1(p):
        out.set_alpha(p)
        la.set_alpha(p)
        rv(n1, p, 0.3, 0.8)

    def s2(p):
        lc.set_alpha(p)
        rv(n2, p, 0.2, 0.7)

    def s3(p):
        span.set_alpha(0.15 * p)
        rv(n3, p, 0.2, 0.7)

    def s4(p):
        for n_ in notes:
            n_.set_alpha(1 - p)
        for k, b in enumerate(bul):
            rv(b, p, k * 0.2, k * 0.2 + 0.25)

    return [s0, s1, s2, s3, s4], [
        "Practical cautions. Outliers can pull a fitted line strongly, because squared errors give extreme points a lot of weight.",
        "Here one point far from the cloud shifts the line noticeably, shown in pink. Always inspect the data before trusting the model.",
        "Without that point, the line is the green dashed one. The difference is the influence of a single observation.",
        "Never extrapolate far beyond the range of your data. The straight line may not hold there.",
        "Finally, a coefficient describes association, not cause, unless the study was designed to test causation. Extensions include Ridge and Lasso regularisation, polynomial features, and logistic regression for categories.",
    ]


def b_summary(fig):
    base(fig)
    title = T(fig, 0.5, 0.90, "Summary", size=34, weight="bold", ha="center")
    items = [
        "Linear regression models the target as a weighted sum of inputs, fitted by minimising squared residuals.",
        "Solve with the closed form (OLS) or with gradient descent. Both reach the same optimum.",
        "Judge the model on a held-out test set with R squared, RMSE and MAE, and always check residual plots.",
        "Watch for overfitting, outliers, extrapolation, and the difference between association and cause.",
        "Assignment: fit a model to your own dataset, check the residuals, and explain what each coefficient means.",
    ]
    objs = [T(fig, 0.08, 0.74 - k * 0.12, "•  " + s, size=22) for k, s in enumerate(items)]
    thanks = T(fig, 0.5, 0.12, "Thank you. Next lecture: regularisation and polynomial features.", size=24, color=GOOD, ha="center")

    def s0(p):
        rv(title, p, 0, 0.4)

    def make(k):
        def f(p):
            rv(objs[k], p, 0, 0.4)
        return f

    stages = [s0] + [make(k) for k in range(len(items))] + [lambda p: rv(thanks, p, 0, 0.4)]
    return stages, [
        "Let us summarise what we covered.",
        "Linear regression models the target as a weighted sum of inputs, fitted by minimising squared residuals.",
        "We can solve it with the closed form, or with gradient descent. Both reach the same optimum.",
        "Judge the model on a held-out test set, with R squared, RMSE and MAE, and always check the residual plots.",
        "Watch for overfitting, outliers, extrapolation, and the difference between association and cause.",
        "Your assignment: fit a model to a dataset of your own, check the residuals, and explain what each coefficient means.",
        "Thank you. In the next lecture we cover regularisation and polynomial features.",
    ]


BUILDERS = [
    ("l01_title", b_title),
    ("l02_hook", b_hook),
    ("l03_residuals", b_residuals),
    ("l04_model", b_model),
    ("l05_worked", b_worked),
    ("l06_gradient_descent", b_gd),
    ("l07_multiple_categories", b_multi),
    ("l08_real_data", b_real),
    ("l09_overfitting", b_overfit),
    ("l10_metrics", b_metrics),
    ("l11_cautions", b_cautions),
    ("l12_summary", b_summary),
]


# ---------------- rendering ----------------
_KOKORO = None
KOKORO_DIR = "/tmp/claude-0/-home-claude/b8ab2f83-f331-5791-b9ee-9ec2808144f5/scratchpad/kokoro"
KOKORO_VOICE = "bm_george"   # British male; pace and pitch closest to the reference video


def tts(text, path):
    global _KOKORO
    import soundfile as sf
    from kokoro_onnx import Kokoro
    if _KOKORO is None:
        _KOKORO = Kokoro(os.path.join(KOKORO_DIR, "kokoro-v1.0.int8.onnx"),
                         os.path.join(KOKORO_DIR, "voices-v1.0.bin"))
    samples, sr = _KOKORO.create(text, voice=KOKORO_VOICE, speed=1.0, lang="en-us")
    raw = path + ".raw.wav"
    sf.write(raw, samples, sr)
    # clean up: remove rumble, gently even out levels, mono at the video's audio rate
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
                    "-af", ("highpass=f=70,"
                            "acompressor=threshold=-20dB:ratio=2.5:attack=10:release=200,"
                            "loudnorm=I=-22:TP=-2:LRA=8"),
                    "-ar", str(SR), "-ac", "1", path], check=True)
    os.remove(raw)
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR, w.getframerate()
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def draw(fig, stages, starts, durs, t):
    k = int(np.searchsorted(starts, t, side="right") - 1)
    k = min(max(k, 0), len(stages) - 1)
    p = float(np.clip((t - starts[k]) / durs[k], 0, 1))
    for j in range(k):
        stages[j](1.0)
    stages[k](p)
    fig.canvas.draw()


def run_scene(fig, name, builder, mode):
    stages, narr = builder(fig)
    assert len(stages) == len(narr), f"{name}: {len(stages)} stages vs {len(narr)} narration"
    segs = [tts(t, f"{OUT}/{name}_{k}.wav") for k, t in enumerate(narr)]
    durs = np.array([len(a) / SR + PAUSE for a in segs])
    starts = np.concatenate([[0.0], np.cumsum(durs)[:-1]])
    total = durs.sum() + 0.6
    if mode == "preview":
        for k in range(len(stages)):
            draw(fig, stages, starts, durs, starts[k] + 0.9 * durs[k])
            fig.savefig(f"{OUT}/prev_{name}_{k}.png", dpi=100, facecolor=BG)
        print("preview", name, f"{total:.1f}s", flush=True)
        return total
    N = int(round(total * FPS))
    aud = np.zeros(int(round(total * SR)), dtype=np.int16)
    for k, a in enumerate(segs):
        s0 = int(round(starts[k] * SR))
        aud[s0:s0 + len(a)] = a
    wavp = f"{OUT}/{name}_audio.wav"
    with wave.open(wavp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(aud.tobytes())
    part = f"{OUT}/{name}.part.mp4"
    final = f"{OUT}/{name}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", wavp, "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", "-shortest", part]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(N):
        draw(fig, stages, starts, durs, i / FPS)
        proc.stdin.write(np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed on {name}")
    os.replace(part, final)
    print("done", name, f"{total:.1f}s", flush=True)
    return total


def main():
    mode = sys.argv[1]
    only = sys.argv[2:]
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    done = []
    for name, b in BUILDERS:
        if only and name not in only:
            continue
        run_scene(fig, name, b, mode)
        done.append(name)
    if mode == "full" and not only:
        with open(f"{OUT}/concat.txt", "w") as f:
            for name, _ in BUILDERS:
                f.write(f"file '{OUT}/{name}.mp4'\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", f"{OUT}/concat.txt", "-c", "copy", FINAL], check=True)
        print("final written", FINAL, flush=True)


if __name__ == "__main__":
    main()
