import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from stage0_videos import b_title, b_bullets, b_code, head, hide
from lecture_video import axes, T, rv, run_scene, W, H, OUT, BG, FG, ACC, ACC2, MUTED, GOOD, WARN
import stage1_videos as S1

VID = "/home/claude/learning_studio/videos"


def fig_reset(fig, title):
    fig.clf(); fig.set_facecolor(BG); head(fig, title)


def b_scatter_fit(title, narr):
    """Points appear, then a line, then polynomial curves for degrees 1, 3 and 9."""
    def build(fig):
        fig_reset(fig, title)
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 1, 30); y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 30)
        ax = axes(fig, [0.08, 0.14, 0.86, 0.7], "x", "y", "", visible=True)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-1.6, 1.6)
        pts = ax.scatter(x, y, color=ACC, s=60); hide(pts)
        xs = np.linspace(0, 1, 300)
        curves = {}
        for d, col in [(1, ACC2), (3, GOOD), (9, WARN)]:
            c = np.polyfit(x, y, d)
            ln, = ax.plot(xs, np.polyval(c, xs), color=col, lw=3); hide(ln); curves[d] = ln
        note = fig.text(0.5, 0.02, "", color=FG, fontsize=18, ha="center")
        def stage_curve(d, msg):
            def st(p):
                note.set_text(msg)
                return [rv(curves[d], p, 0, 0.5), rv(note, p, 0, 0.4)]
            return st
        stages = [lambda p: rv(pts, p, 0, 0.5),
                  stage_curve(1, "Degree 1: a straight line. Too simple, so the error is high."),
                  stage_curve(3, "Degree 3: a balanced fit. Both errors are low."),
                  stage_curve(9, "Degree 9: chases the noise. Training error is tiny, test error is higher.")]
        return stages, narr
    return build


def b_house_fit(title, narr):
    """Five houses (area, price in lakh), the rule price = 2.8 x area, and its errors."""
    def build(fig):
        fig_reset(fig, title)
        area = np.array([50, 80, 65, 120, 95.]); price = np.array([120, 210, 160, 340, 250.])
        ax = axes(fig, [0.1, 0.16, 0.86, 0.7], "area (m²)", "price (lakh)", "", visible=True)
        ax.set_xlim(40, 130); ax.set_ylim(0, 380)
        pts = ax.scatter(area, price, color=ACC, s=90); hide(pts)
        xs = np.linspace(40, 130, 100)
        ln, = ax.plot(xs, 2.8 * xs, color=ACC2, lw=3); hide(ln)
        errs = [ax.plot([a, a], [min(p, 2.8 * a), max(p, 2.8 * a)], color=WARN, lw=3)[0] for a, p in zip(area, price)]
        hide(*errs)
        note = fig.text(0.5, 0.03, "", color=GOOD, fontsize=18, ha="center")
        def st_note(msg):
            def st(p):
                note.set_text(msg)
                return rv(note, p, 0, 0.4)
            return st
        return [lambda p: rv(pts, p, 0, 0.5),
                lambda p: [rv(ln, p, 0, 0.5), st_note("Rule: price = 2.8 × area")(p)],
                lambda p: [[rv(e, p, 0, 0.5) for e in errs], st_note("Orange bars are the errors of this rule")(p)][1],
                st_note("Mean absolute error of this rule = 15.2 lakh")], narr
    return build


def b_split(title, narr):
    def build(fig):
        fig_reset(fig, title)
        ax = fig.add_axes([0.08, 0.3, 0.84, 0.36]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        whole = Rectangle((0, 0.4), 1.0, 0.4, color=ACC, alpha=0.9); ax.add_patch(whole); hide(whole)
        train = Rectangle((0, 0.4), 0.8, 0.4, color=ACC2, alpha=0.9); ax.add_patch(train); hide(train)
        test = Rectangle((0.8, 0.4), 0.2, 0.4, color=WARN, alpha=0.9); ax.add_patch(test); hide(test)
        t1 = ax.text(0.5, 0.2, "1000 customer rows", color=FG, fontsize=22, ha="center"); t1.set_alpha(0)
        t2 = ax.text(0.4, 0.9, "80%: training, 800 rows", color=ACC2, fontsize=20, ha="center"); t2.set_alpha(0)
        t3 = ax.text(0.9, 0.9, "20%: test, 200", color=WARN, fontsize=18, ha="center"); t3.set_alpha(0)
        note = fig.text(0.5, 0.08, "Test rows stay locked away until the final evaluation", color=GOOD, fontsize=18, ha="center"); note.set_alpha(0)
        return [lambda p: [rv(whole, p, 0, 0.5), rv(t1, p, 0, 0.5)],
                lambda p: [rv(train, p, 0, 0.5), rv(test, p, 0, 0.5), rv(t2, p, 0, 0.5), rv(t3, p, 0, 0.5)],
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_folds(title, narr):
    def build(fig):
        fig_reset(fig, title)
        ax = fig.add_axes([0.06, 0.3, 0.88, 0.4]); ax.axis("off"); ax.set_xlim(0, 5); ax.set_ylim(0, 1)
        blocks = []
        for k in range(5):
            r = Rectangle((k + 0.05, 0.1), 0.9, 0.8, color=ACC2, alpha=0.85); ax.add_patch(r); blocks.append(r)
            ax.text(k + 0.5, 0.5, f"fold {k+1}", color=FG, fontsize=18, ha="center", va="center")
        vals = [1.0, 0.833, 1.0, 1.0, 0.933]
        scores = [ax.text(k + 0.5, -0.15, "", color=GOOD, fontsize=16, ha="center") for k in range(5)]
        note = fig.text(0.5, 0.08, "mean of the five scores = 0.953", color=GOOD, fontsize=18, ha="center"); note.set_alpha(0)
        def turn(k_list):
            def st(p):
                for j, r in enumerate(blocks):
                    r.set_facecolor(WARN if j in k_list else ACC2)
                for k in k_list:
                    scores[k].set_text(f"{vals[k]:.3f}")
                return None
            return st
        return [turn([0]), turn([1, 2, 3, 4]), lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_confusion(title, narr):
    def build(fig):
        fig_reset(fig, title)
        ax = fig.add_axes([0.25, 0.22, 0.5, 0.56]); ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.axis("off")
        cells = {"TP": (0, 1, "15", GOOD), "FN": (1, 1, "5", WARN), "FP": (0, 0, "4", WARN), "TN": (1, 0, "76", GOOD)}
        texts = {}
        for name, (cx, cy, val, col) in cells.items():
            r = Rectangle((cx, cy), 1, 1, color=col, alpha=0.25); ax.add_patch(r); hide(r)
            tt = ax.text(cx + 0.5, cy + 0.6, val, color=FG, fontsize=34, ha="center", weight="bold"); tt.set_alpha(0)
            tl = ax.text(cx + 0.5, cy + 0.2, name, color=MUTED, fontsize=16, ha="center"); tl.set_alpha(0)
            texts[name] = (tt, tl)
        ax.text(0.5, 2.1, "predicted spam", color=MUTED, fontsize=16, ha="center")
        ax.text(1.5, 2.1, "predicted not spam", color=MUTED, fontsize=16, ha="center")
        ax.text(-0.15, 1.5, "spam", color=MUTED, fontsize=16, ha="right", va="center")
        ax.text(-0.15, 0.5, "not spam", color=MUTED, fontsize=16, ha="right", va="center")
        note = fig.text(0.5, 0.1, "accuracy 0.91   precision 0.79   recall 0.75   F1 0.77", color=GOOD, fontsize=20, ha="center"); note.set_alpha(0)
        def pair(names):
            return lambda p: [x for n in names for x in (rv(texts[n][0], p, 0, 0.5), rv(texts[n][1], p, 0, 0.5))]
        return [pair(["TP", "FN"]), pair(["FP", "TN"]), lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_bars_z(title, narr):
    def build(fig):
        fig_reset(fig, title)
        raw = np.array([10, 20, 30, 40.])
        z = (raw - raw.mean()) / raw.std()
        ax1 = axes(fig, [0.07, 0.16, 0.4, 0.66], "row", "value", "Raw values", visible=True)
        ax2 = axes(fig, [0.55, 0.16, 0.4, 0.66], "row", "z-score", "Standardised", visible=True)
        b1 = ax1.bar(range(4), raw, color=ACC); hide(*b1)
        b2 = ax2.bar(range(4), z, color=GOOD); hide(*b2)
        ax2.axhline(0, color=MUTED, lw=1)
        note = fig.text(0.5, 0.06, "z = (x − mean) / standard deviation = (x − 25) / 11.18", color=FG, fontsize=18, ha="center"); note.set_alpha(0)
        return [lambda p: [rv(b, p, 0, 0.5) for b in b1],
                lambda p: [rv(b, p, 0, 0.5) for b in b2],
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_leak_bars(title, narr):
    def build(fig):
        fig_reset(fig, title)
        ax = axes(fig, [0.12, 0.16, 0.8, 0.66], "", "accuracy", "", visible=True)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["with leak (fake)", "honest"], color=FG, fontsize=16)
        ax.set_ylim(0, 1.05)
        bars = ax.bar([0, 1], [0.88, 0.57], color=[WARN, GOOD]); hide(*bars)
        note = fig.text(0.5, 0.06, "Pure noise: the true accuracy is about 50%", color=GOOD, fontsize=18, ha="center"); note.set_alpha(0)
        return [lambda p: rv(bars[0], p, 0, 0.5), lambda p: rv(bars[1], p, 0, 0.5), lambda p: rv(note, p, 0, 0.4)], narr
    return build


SCENES = {
 "mlintro": [
  ("title", lambda: b_title("What Machine Learning Is", "Learning a rule from examples",
     ["A machine learning model finds a rule from examples instead of having the rule written by hand.",
      "This lesson introduces the main types of learning."])),
  ("fit", lambda: b_house_fit("A rule from examples", [
     "Each dot is one house, with its area and price.",
     "A straight line is a simple rule, and training finds the line that fits best.",
     "Our rule was price equals 2.8 times area, with a mean error of 15.2 lakh.",
     "Training searches for the rule with the smallest error."])),
  ("types", lambda: b_bullets("Three types of learning", [
     "Supervised: inputs with labels, to predict new labels",
     "Unsupervised: inputs only, to find groups",
     "Reinforcement: actions and rewards, to learn a strategy"],
     ["Supervised learning uses inputs with known labels to predict new labels.",
      "Unsupervised learning finds groups in inputs that have no labels.",
      "Reinforcement learning learns from rewards for its actions."])),
  ("code", lambda: b_code("Learn a rule with scikit-learn", [
     [("model = LinearRegression().fit(area, price)", ACC)],
     [("learned slope: 3.14", GOOD), ("learned intercept: -41.19", GOOD)],
     [("prediction for 100 m2: 272.5", GOOD)]],
     ["Fit a linear regression to five houses.",
      "The learned slope is about 3.14 and the intercept is about minus 41.",
      "The model predicts about 272 for a house of 100 square metres."])),
 ],
 "workflow": [
  ("title", lambda: b_title("The ML Workflow", "From a question to a tested model",
     ["Every machine learning project follows a sequence of steps.",
      "Skipping a step is the most common cause of failure."])),
  ("steps", lambda: b_bullets("Seven steps", [
     "Define the problem and what success means",
     "Prepare data, then split into training and test",
     "Train, evaluate on the test rows, deploy, and monitor"],
     ["Define the problem and what success means.",
      "Prepare the data, then split it into training and test sets.",
      "Train the model, evaluate it once on the test rows, deploy it, and keep monitoring."])),
  ("split", lambda: b_split("Splitting the data", [
     "Start with one thousand customer rows.",
     "Put eighty percent in training, which is eight hundred rows, and twenty percent in test, which is two hundred rows.",
     "The test rows stay locked away until the final evaluation."])),
  ("code", lambda: b_code("Train and test on the iris flowers", [
     [("X_train, X_test, y_train, y_test = train_test_split(...)", ACC)],
     [("training rows: 120  test rows: 30", GOOD)],
     [("training accuracy: 0.967", GOOD), ("test accuracy: 1.0", GOOD)]],
     ["The code splits the iris flowers into 120 training rows and 30 test rows.",
      "Training accuracy is about 0.97 on the training rows.",
      "On the 30 test rows, accuracy is 1.0."])),
 ],
 "biasvar": [
  ("title", lambda: b_title("Bias and Variance", "Why models fail on new data",
     ["Two kinds of error explain most model failures: bias and variance.",
      "Let us see them on a noisy curve."])),
  ("fit", lambda: b_scatter_fit("Three polynomial degrees", [
     "We fit noisy points from a sine curve with three polynomial degrees.",
     "Degree one is too simple. Its training and test errors are both high.",
     "Degree three is balanced, with both errors low.",
     "Degree nine learns the noise. Its training error is tiny, but its test error is more than three times higher."])),
  ("code", lambda: b_code("Measure both errors", [
     [("for degree in [1, 3, 9]:", ACC)],
     [("degree 1: train MSE 0.303, test MSE 0.267", WARN)],
     [("degree 3: train MSE 0.051, test MSE 0.050", GOOD)],
     [("degree 9: train MSE 0.018, test MSE 0.067", WARN)]],
     ["Fit three polynomial degrees on the same training rows.",
      "Degree one has high error on both sets, which is bias.",
      "Degree three is the balanced fit, so both of its errors are low.",
      "Degree nine has very low training error but much higher test error, which is variance."])),
 ],
 "cv": [
  ("title", lambda: b_title("Cross-Validation and Tuning", "Scores you can trust",
     ["One test split gives one score, and that score depends on the split.",
      "Cross-validation repeats the test on several splits."])),
  ("folds", lambda: b_folds("Five folds", [
     "The data is cut into five folds. Fold one is the test fold, and the other four train the model.",
     "Each fold takes a turn as the test fold, giving one score per turn.",
     "The five scores are averaged to give the final cross-validation score."])),
  ("code", lambda: b_code("Cross-validation and tuning in code", [
     [("cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0))", ACC)],
     [("fold scores: [1.0, 0.833, 1.0, 1.0, 0.933]", GOOD)],
     [("GridSearchCV over C = 0.01, 1, 100", ACC)],
     [("best setting C: 100, CV score 0.98", GOOD)]],
     ["Cross-validation trains five models, one for each fold.",
      "The five fold scores average to about 0.95.",
      "Grid search compares three settings for C.",
      "The best setting, C equals 100, has a cross-validated score of 0.98."])),
 ],
 "metrics": [
  ("title", lambda: b_title("Evaluation Metrics", "What kind of mistakes does the model make?",
     ["Accuracy alone can hide serious failures.",
      "Metrics show exactly where the mistakes are."])),
  ("confusion", lambda: b_confusion("Confusion matrix: 100 emails", [
     "Twenty emails are spam. The filter catches fifteen, and misses five. It wrongly flags four good emails.",
     "Seventy six good emails pass correctly, which gives the four numbers in the matrix.",
     "From these four numbers we compute accuracy, precision, recall and F1."])),
  ("bullets", lambda: b_bullets("Which metric to use", [
     "Missing a disease is costly: check recall",
     "Blocking a real email is costly: check precision",
     "With rare events, accuracy alone misleads"],
     ["When missing a case is costly, favour recall.",
      "When wrongly flagging is costly, favour precision.",
      "With rare events, a model that never flags anything can still look accurate."])),
  ("code", lambda: b_code("Metrics from a confusion matrix", [
     [("TP, FP, FN, TN: 15 4 5 76", ACC)],
     [("accuracy: 0.91", GOOD), ("precision: 0.789", GOOD)],
     [("recall: 0.75", GOOD), ("F1: 0.769", GOOD)]],
     ["The code reproduces the same four counts.",
      "Accuracy is 0.91 and precision is 0.79.",
      "Recall is 0.75 and F1 is 0.77."])),
 ],
 "feateng": [
  ("title", lambda: b_title("Feature Engineering", "Preparing the inputs a model learns from",
     ["A model learns from its features.",
      "Changing and creating features often matters more than the algorithm."])),
  ("z", lambda: b_bars_z("Standardising values", [
     "Take four values: ten, twenty, thirty and forty. Their mean is twenty five.",
     "Standardisation subtracts the mean and divides by the standard deviation.",
     "Ten becomes minus one point three four, and forty becomes plus one point three four."])),
  ("code", lambda: b_code("Scale and encode in code", [
     [("StandardScaler().fit_transform(values)", ACC)],
     [("z-scores: [-1.342 -0.447 0.447 1.342]", GOOD)],
     [("OneHotEncoder(...).fit_transform(cities)", ACC)],
     [("one-hot columns: Delhi, Pune", GOOD)]],
     ["The scaler produces the same z-scores we computed by hand.",
      "Minus one point three four, minus zero point four four seven, and so on.",
      "Next, the encoder turns each city into its own column.",
      "Delhi and Pune each get a yes or no column."])),
 ],
 "leak": [
  ("title", lambda: b_title("Data Leakage", "When a model cheats without knowing it",
     ["Data leakage makes a model look excellent in testing and fail in real use.",
      "Let us see how it happens."])),
  ("bullets", lambda: b_bullets("Two forms of leakage", [
     "Target leakage: a feature known only after the outcome",
     "Preparation leakage: scaling or selecting features on all rows",
     "Fix: split first, and use a pipeline"],
     ["Target leakage uses a feature that is only known after the outcome.",
      "Preparation leakage fits a scaler or a feature selector on all the rows, including the test rows.",
      "Split the data first, and use a pipeline so each fold is prepared correctly."])),
  ("bars", lambda: b_leak_bars("Pure noise, two pipelines", [
     "We use random features and random labels, so the true accuracy is about fifty percent.",
     "Choosing the best features before splitting gives a score of about eighty eight percent. This is fake.",
     "Doing the selection inside each fold gives an honest score of about fifty seven percent."])),
  ("code", lambda: b_code("The leak in code", [
     [("X_leaky = SelectKBest(f_classif, k=20).fit(X, y).transform(X)", WARN)],
     [("leaky accuracy: 0.88", WARN)],
     [("pipeline: selection inside each fold", GOOD)],
     [("honest accuracy: 0.57", GOOD)]],
     ["Selecting features with all the labels first makes the score look far too good.",
      "The fake score is close to eighty eight percent on pure noise.",
      "Putting the selection inside each fold, in a pipeline, is the honest method.",
      "Its score is near fifty seven percent, which is what chance gives."])),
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
        name = f"s2{topic}_{key}"
        run_scene(fig, name, mk(), mode)
        names.append(name)
    if mode == "full":
        concat(topic, names)


if __name__ == "__main__":
    main()
