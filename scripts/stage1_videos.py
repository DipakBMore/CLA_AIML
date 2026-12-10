import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import stage0_videos as S0
from stage0_videos import b_title, b_bullets, b_code, head, hide
from lecture_video import axes, T, rv, run_scene, W, H, OUT, BG, FG, ACC, ACC2, MUTED, GOOD, WARN

VID = "/home/claude/learning_studio/videos"


def fig_reset(fig, title):
    fig.clf(); fig.set_facecolor(BG); head(fig, title)


def b_quiver(narr):
    def build(fig):
        fig_reset(fig, "Vectors as arrows")
        ax = axes(fig, [0.08, 0.12, 0.6, 0.74], "x", "y", "", visible=True)
        ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.5, 4.5); ax.set_aspect("equal")
        qa = ax.quiver(0, 0, 2, 1, angles="xy", scale_units="xy", scale=1, color=ACC, width=0.01)
        qb = ax.quiver(0, 0, 1, 2, angles="xy", scale_units="xy", scale=1, color=ACC2, width=0.01)
        qs = ax.quiver(0, 0, 3, 3, angles="xy", scale_units="xy", scale=1, color=GOOD, width=0.01)
        hide(qb, qs)
        ta = ax.text(2.1, 0.9, "a = [2, 1]", color=ACC, fontsize=18); ta.set_alpha(0)
        tb = ax.text(0.9, 2.1, "b = [1, 2]", color=ACC2, fontsize=18); tb.set_alpha(0)
        ts = ax.text(3.1, 3.1, "a + b = [3, 3]", color=GOOD, fontsize=18); ts.set_alpha(0)
        return [lambda p: rv(qa, p, 0, 0.5) or rv(ta, p, 0, 0.5),
                lambda p: [rv(qb, p, 0, 0.5), rv(tb, p, 0, 0.5)],
                lambda p: [rv(qs, p, 0, 0.5), rv(ts, p, 0, 0.5)]], narr
    return build


def b_curve(narr):
    def build(fig):
        fig_reset(fig, "The slope of a curve")
        ax = axes(fig, [0.1, 0.14, 0.84, 0.7], "x", "f(x) = x squared", "", visible=True)
        ax.set_xlim(-3, 3); ax.set_ylim(-1, 9)
        xs = np.linspace(-3, 3, 200)
        curve, = ax.plot(xs, xs ** 2, color=ACC, lw=3); hide(curve)
        tl = np.linspace(1, 3, 10)
        line, = ax.plot(tl, 4 + 4 * (tl - 2), color=ACC2, lw=3); hide(line)
        dot = ax.scatter([2], [4], color=GOOD, s=90); hide(dot)
        note = ax.text(-2.8, 7.5, "Slope at x = 2 is 4", color=GOOD, fontsize=20); hide(note)
        return [lambda p: rv(curve, p, 0, 0.5),
                lambda p: [rv(line, p, 0, 0.5), rv(dot, p, 0, 0.5)],
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_dice(narr):
    def build(fig):
        fig_reset(fig, "Probability: two dice")
        ax = axes(fig, [0.1, 0.14, 0.84, 0.7], "sum of two dice", "number of outcomes", "", visible=True)
        sums = np.arange(2, 13); counts = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1])
        bars = ax.bar(sums, counts, color=ACC); hide(*bars)
        ax.set_xticks(sums); ax.set_ylim(0, 8)
        hi = ax.bar([7], [6], color=GOOD); hide(*hi)
        note = ax.text(2.2, 7.1, "P(sum = 7) = 6/36, about 0.167", color=GOOD, fontsize=20); hide(note)
        return [lambda p: [rv(b, p, 0, 0.5) for b in bars],
                lambda p: [rv(b, p, 0, 0.5) for b in hi],
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_normal(narr):
    def build(fig):
        fig_reset(fig, "The normal distribution")
        ax = axes(fig, [0.1, 0.14, 0.84, 0.7], "value", "density", "", visible=True)
        xs = np.linspace(-4, 4, 300); pdf = np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi)
        curve, = ax.plot(xs, pdf, color=ACC, lw=3); hide(curve)
        m = np.abs(xs) <= 1
        fill = ax.fill_between(xs[m], pdf[m], color=GOOD, alpha=0.5); hide(fill)
        note = ax.text(-3.8, 0.33, "About 68% of values lie within one standard deviation of the mean", color=FG, fontsize=18); hide(note)
        return [lambda p: rv(curve, p, 0, 0.5),
                lambda p: rv(fill, p, 0, 0.5),
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_clt(narr):
    def build(fig):
        fig_reset(fig, "Why the bell shape appears")
        rng = np.random.default_rng(0)
        single = rng.exponential(1.0, 5000)
        means = rng.exponential(1.0, (5000, 30)).mean(axis=1)
        ax1 = axes(fig, [0.06, 0.16, 0.41, 0.66], "one value", "count", "Single values (skewed)", visible=True)
        ax2 = axes(fig, [0.55, 0.16, 0.41, 0.66], "average of 30 values", "count", "Averages (bell shaped)", visible=True)
        _, _, p1 = ax1.hist(single, bins=40, color=ACC); hide(*p1)
        _, _, p2 = ax2.hist(means, bins=40, color=ACC2); hide(*p2)
        note = fig.text(0.5, 0.06, "Averages of many samples look normal, even when the data does not", color=GOOD, fontsize=18, ha="center"); note.set_alpha(0)
        return [lambda p: [rv(b, p, 0, 0.5) for b in p1],
                lambda p: [rv(b, p, 0, 0.5) for b in p2],
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_loss(narr):
    def build(fig):
        fig_reset(fig, "Gradient descent path")
        ax = axes(fig, [0.1, 0.14, 0.84, 0.7], "w", "loss", "", visible=True)
        ws = np.linspace(-1, 6, 200)
        curve, = ax.plot(ws, (ws - 3) ** 2, color=ACC, lw=3); hide(curve)
        w, path = 0.0, [0.0]
        for _ in range(20):
            w = w - 0.1 * 2 * (w - 3); path.append(w)
        path = np.array(path)
        pl, = ax.plot(path, (path - 3) ** 2, color=ACC2, marker="o", lw=2); hide(pl)
        note = ax.text(0.2, 7.5, "Each step moves downhill, towards w = 3", color=GOOD, fontsize=18); hide(note)
        return [lambda p: rv(curve, p, 0, 0.5),
                lambda p: rv(pl, p, 0, 0.6),
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


SCENES = {
 "linalg": [
  ("title", lambda: b_title("Linear Algebra", "Vectors and matrices: the language of data",
     ["Data, images and neural networks are all stored as vectors and matrices.",
      "Linear algebra describes how to compute with them."])),
  ("basics", lambda: b_bullets("Vectors and matrices", [
     "A vector is an ordered list of numbers",
     "The dot product multiplies matching entries and adds them",
     "A matrix times a vector transforms the vector",
     "The transpose swaps rows and columns"],
     ["A vector is an ordered list of numbers, like an arrow.",
      "The dot product multiplies matching entries, then adds them up.",
      "A matrix times a vector transforms it, for example by stretching or rotating.",
      "The transpose swaps rows and columns, and many formulas use it.",
      "Those four ideas cover most of the algebra you need."])),
  ("arrows", lambda: b_quiver(
     ["Here are two vectors, a and b, drawn as arrows.",
      "Adding them gives a new arrow, made by placing one after the other.",
      "Every model prediction is built from sums like this, scaled by weights."])),
  ("code", lambda: b_code("Matrices in code", [
     [("import numpy as np", ACC), ("A = np.array([[3, 0], [1, 2]])", ACC), ("x = np.array([2, 1])", ACC)],
     [("print(A @ x)", ACC), ("[6 4]", GOOD)],
     [("print(np.dot([1, 2, 3], [4, 5, 6]))", ACC), ("32", GOOD)]],
     ["Import NumPy and define a matrix A and a vector x.",
      "The at sign multiplies a matrix by a vector.",
      "np dot gives the dot product of two vectors."])),
 ],
 "calc": [
  ("title", lambda: b_title("Calculus", "Rates of change and the direction of steepest descent",
     ["Training a model means changing its numbers to reduce error.",
      "Calculus tells us which way to change them, and by how much."])),
  ("slope", lambda: b_curve(
     ["The derivative of a function is its slope at a point.",
      "Here is the tangent line at x equals 2. Its slope is 4.",
      "So the derivative of x squared at 2 is 4."])),
  ("gradient", lambda: b_bullets("Gradient and descent", [
     "The gradient is the vector of partial derivatives",
     "It points in the direction of steepest increase",
     "Step against it to reduce the loss"],
     ["When there are several inputs, the gradient collects all their slopes.",
      "It points in the direction in which the function rises fastest.",
      "To reduce a loss, step the other way. This is gradient descent."])),
  ("code", lambda: b_code("Approximating a derivative", [
     [("def f(x):", ACC), ("    return x ** 2", ACC)],
     [("slope = (f(x0 + h) - f(x0)) / h", ACC), ("h=0.001: approximate slope = 4.0010", GOOD)],
     [("print('exact derivative at 2 is 4')", ACC), ("exact derivative of x^2 at x = 2 is 4", GOOD)]],
     ["Define the function, then measure its slope over a tiny step h.",
      "As h gets smaller, the estimate approaches the exact slope.",
      "The exact answer here is 4, which matches."])),
 ],
 "prob": [
  ("title", lambda: b_title("Probability", "How likely is an event, and how sure can we be?",
     ["Real data is uncertain. Probability expresses how confident a model is.",
      "Let's start with the basic rules."])),
  ("rules", lambda: b_bullets("Basic rules", [
     "A probability is a number from 0 to 1",
     "Probabilities of all outcomes add up to 1",
     "Independent events multiply",
     "Conditional probability is P(A given B)"],
     ["A probability is a number from zero to one.",
      "The probabilities of all possible outcomes add up to one.",
      "Independent events multiply, for example two fair coins both showing heads.",
      "Conditional probability asks: how likely is A, once we know B happened?"])),
  ("dice", lambda: b_dice(
     ["Roll two dice. Count how many of the 36 outcomes give each total.",
      "The sum of 7 is the most common, with 6 of the 36 outcomes.",
      "So the probability of a sum of 7 is six thirty-sixths."])),
  ("code", lambda: b_code("Estimate by simulation", [
     [("rng = np.random.default_rng(0)", ACC), ("rolls = rng.integers(1, 7, size=(100000, 2))", ACC)],
     [("sums = rolls.sum(axis=1)", ACC), ("print(np.mean(sums == 7))", ACC), ("0.168", GOOD)]],
     ["Simulate 100,000 rolls of two dice.",
      "The share of rolls that total 7 is close to the exact value, one sixth."])),
 ],
 "dist": [
  ("title", lambda: b_title("Common Distributions", "The shapes that data often takes",
     ["A distribution describes how values are spread.",
      "Knowing the shape tells you which methods are reasonable."])),
  ("normal", lambda: b_normal(
     ["The normal distribution is the bell curve. Heights often follow it.",
      "The shaded part covers one standard deviation either side of the mean.",
      "That is about 68 percent of the values."])),
  ("shapes", lambda: b_bullets("Common shapes", [
     "Normal: measurements like heights, a bell curve",
     "Binomial: successes in a fixed number of trials",
     "Poisson: events per time period, such as visitors",
     "Always plot a histogram before you assume a shape"],
     ["Here are four shapes you will meet often.",
      "The normal distribution describes many measurements, such as heights.",
      "The binomial counts successes in a fixed number of trials, such as heads in ten tosses.",
      "The Poisson counts events per time period, such as website visitors per minute.",
      "Always plot your data before choosing a model."])),
  ("code", lambda: b_code("Check the normal rule", [
     [("heights = rng.normal(170, 10, 10000)", ACC), ("mu, sigma = heights.mean(), heights.std()", ACC)],
     [("within = np.mean(np.abs(heights - mu) <= sigma)", ACC), ("share within one std: 0.687", GOOD)]],
     ["Simulate 10,000 heights with mean 170 and standard deviation 10.",
      "The share within one standard deviation comes out close to 68 percent."])),
 ],
 "stats": [
  ("title", lambda: b_title("Statistics", "From a sample to a conclusion",
     ["Statistics turns a sample into conclusions about a larger group.",
      "It also tells you how much to trust them."])),
  ("clt", lambda: b_clt(
     ["Take one value from a skewed distribution. It is lopsided.",
      "Now take the average of thirty values, and repeat many times.",
      "The averages form a bell shape. This is the central limit theorem."])),
  ("ci", lambda: b_bullets("Confidence intervals", [
     "A sample mean is an estimate of the true mean",
     "The standard error shrinks as the sample grows",
     "A 95 percent interval is the mean plus or minus 1.96 standard errors",
     "A p-value is evidence, not proof"],
     ["A sample mean is only an estimate of the true mean.",
      "The standard error shrinks as the sample grows.",
      "A ninety-five percent confidence interval is the mean plus or minus 1.96 standard errors.",
      "A small p-value is evidence against nothing happening, not proof."])),
  ("code", lambda: b_code("Mean and confidence interval", [
     [("sample = rng.normal(50, 8, size=40)", ACC), ("se = sample.std(ddof=1) / np.sqrt(40)", ACC)],
     [("print(f'sample mean: {mean:.2f}')", ACC), ("sample mean: 50.03", GOOD)],
     [("print(f'95% confidence interval: ({low:.2f}, {high:.2f})')", ACC), ("95% confidence interval: (47.68, 52.38)", GOOD)]],
     ["Draw 40 measurements and compute the standard error.",
      "The sample mean is about 50.",
      "The 95 percent interval gives a range for the true mean."])),
 ],
 "optim": [
  ("title", lambda: b_title("Optimisation Basics", "Finding the lowest point of a loss",
     ["Training a model means finding the parameters that make the loss smallest.",
      "Gradient descent is the main tool for this."])),
  ("path", lambda: b_loss(
     ["The loss here is w minus 3, squared. Its lowest point is at w equals 3.",
      "Gradient descent starts at zero and takes steps downhill.",
      "After twenty steps, it is very close to the minimum."])),
  ("lr", lambda: b_bullets("Learning rate and local minima", [
     "Too small a learning rate makes training slow",
     "Too large a learning rate makes the loss overshoot",
     "Some losses have several valleys, so descent can get stuck",
     "A convex loss has one valley, so descent finds it"],
     ["The learning rate sets the size of each step.",
      "Too small, and training is very slow.",
      "Too large, and the steps overshoot and the loss can grow.",
      "Some losses have several valleys, so descent can get stuck.",
      "A convex loss, such as linear regression's, has only one valley."])),
  ("code", lambda: b_code("Gradient descent in code", [
     [("w, lr = 0.0, 0.1", ACC), ("for step in range(1, 21):", ACC), ("    w = w - lr * 2 * (w - 3)", ACC)],
     [("step 20: w = 2.9654, loss = 0.001196", GOOD)]],
     ["Start at zero, with a learning rate of 0.1.",
      "Each step moves against the gradient. After twenty steps, w is close to 3."])),
 ],
}


def concat(topic, names):
    lst = f"{OUT}/{topic}_concat.txt"
    with open(lst, "w") as f:
        for n in names:
            f.write(f"file '{OUT}/{n}.mp4'\n")
    final = f"{VID}/{topic}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", final + ".part.mp4"], check=True)
    os.replace(final + ".part.mp4", final)
    print("final", final, flush=True)


def main():
    mode, topic = sys.argv[1], sys.argv[2]
    os.makedirs(VID, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    names = []
    for key, mk in SCENES[topic]:
        name = f"s1{topic}_{key}"
        run_scene(fig, name, mk(), mode)
        names.append(name)
    if mode == "full":
        concat(topic, names)


if __name__ == "__main__":
    main()
