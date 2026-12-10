import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lecture_video as L
from lecture_video import base, axes, T, rv, run_scene, W, H, FPS, OUT, BG, FG, ACC, ACC2, MUTED, GOOD, WARN

MONO = "DejaVu Sans Mono"
VID = "/home/claude/learning_studio/videos"
COLS = {"computers": "Computer literacy and Git", "python": "Python programming",
        "pydata": "NumPy, pandas and Matplotlib", "cleaning": "Data cleaning and exploration"}


def hide(*arts):
    for a in arts:
        a.set_alpha(0.0)


def head(fig, title):
    fig.text(0.06, 0.9, title, fontsize=34, weight="bold", color=ACC, va="center")


def b_title(title, sub, narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG)
        a = T(fig, 0.5, 0.56, title, size=56, weight="bold", ha="center")
        b = T(fig, 0.5, 0.42, sub, size=24, color=ACC, ha="center")
        stages = [lambda p: rv(a, p, 0, 0.4), lambda p: rv(b, p, 0, 0.4)]
        stages += [lambda p: None] * (len(narr) - 2)
        return stages, narr
    return build


def b_bullets(title, items, narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, title)
        stages = []
        for k, it in enumerate(items):
            tx = T(fig, 0.08, 0.74 - k * 0.12, "•  " + it, size=24)
            stages.append(lambda p, tx=tx: rv(tx, p, 0, 0.4))
        return ([lambda p: None] + stages if len(narr) == len(items) + 1 else stages), narr
    return build


def b_code(title, groups, narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, title)
        panel = fig.add_axes([0.05, 0.08, 0.9, 0.74])
        panel.set_facecolor("#020617"); panel.set_xticks([]); panel.set_yticks([])
        for s in panel.spines.values():
            s.set_color(MUTED)
        stages, y = [], 0.92
        for g in groups:
            arts = []
            for line, colr in g:
                t = panel.text(0.03, y, line, fontsize=19, family=MONO, color=colr,
                               va="center", transform=panel.transAxes)
                t.set_alpha(0.0); arts.append(t); y -= 0.085
            y -= 0.04
            stages.append(lambda p, arts=arts: [rv(a, p, 0, 0.4) for a in arts])
        return stages, narr
    return build


def b_bars(narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, "Find the gaps")
        cols = ["age", "income", "city", "score", "signup"]
        before = [12, 5, 4, 9, 2]
        ax1 = axes(fig, [0.08, 0.16, 0.4, 0.66], "column", "missing values", "Before cleaning", visible=True)
        ax2 = axes(fig, [0.55, 0.16, 0.4, 0.66], "column", "missing values", "After cleaning", visible=True)
        for ax in (ax1, ax2):
            ax.set_ylim(0, 15); ax.set_xticks(range(5)); ax.set_xticklabels(cols, rotation=20)
        b1 = ax1.bar(range(5), before, color=WARN)
        ax2.bar(range(5), [0] * 5, color=GOOD)
        hide(*b1)
        ok = ax2.text(2, 7, "0 missing values", color=GOOD, ha="center", fontsize=20)
        ok.set_alpha(0.0)
        return [lambda p: [rv(c, p, 0, 0.5) for c in b1], lambda p: rv(ok, p, 0, 0.5)], narr
    return build


def b_box(narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, "Spot the outliers")
        rng = np.random.default_rng(3)
        data = np.concatenate([rng.normal(50, 5, 80), [88, 95, 8]])
        ax = axes(fig, [0.08, 0.14, 0.42, 0.7], "", "value", "Raw values", visible=True)
        ax.set_xlim(0.4, 1.6); ax.set_xticks([])
        xs = np.linspace(0.8, 1.2, len(data))
        sc = ax.scatter(xs, data, color=ACC, s=30); hide(sc)
        bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                        flierprops=dict(marker="o", markerfacecolor=WARN, markeredgecolor=WARN))
        for b in bp["boxes"]:
            b.set_facecolor("#1e3a8a")
        plt.setp(bp["whiskers"], color=MUTED); plt.setp(bp["caps"], color=MUTED)
        plt.setp(bp["medians"], color=ACC2)
        arts = [a for v in bp.values() for a in v]
        hide(*arts)
        notes = [T(fig, 0.56, 0.66 - k * 0.12, s, size=20, color=c) for k, (s, c) in enumerate([
            ("Box: the middle half of the values", FG),
            ("Whiskers: the usual range", FG),
            ("Dots: outliers, check them first", WARN)])]
        return [lambda p: [rv(sc, p, 0, 0.5)],
                lambda p: [rv(a, p, 0, 0.5) for a in arts],
                lambda p: [rv(n, p, 0, 0.4) for n in notes]], narr
    return build


def b_broadcast(narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, "Broadcasting")
        a = [1, 2, 3]; b = [10, 20, 30, 40]
        col = [T(fig, 0.25, 0.6 - i * 0.12, str(v), size=30, color=ACC2, ha="center") for i, v in enumerate(a)]
        row = [T(fig, 0.45 + j * 0.12, 0.8, str(v), size=30, color=ACC, ha="center") for j, v in enumerate(b)]
        grid = [T(fig, 0.45 + j * 0.12, 0.6 - i * 0.12, str(a[i] + b[j]), size=30, ha="center")
                for i in range(3) for j in range(4)]
        note = T(fig, 0.06, 0.16, "No loops needed. NumPy stretches the smaller array to match.", size=22, color=GOOD)
        hide(*grid)
        return [lambda p: ([rv(c, p, 0, 0.5) for c in col] + [rv(r, p, 0, 0.5) for r in row]),
                lambda p: [rv(g, p, 0, 0.5) for g in grid],
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


def b_fit(narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, "Charts with Matplotlib")
        ax = axes(fig, [0.1, 0.14, 0.85, 0.7], "area (m2)", "price (thousand)", "", visible=True)
        rng = np.random.default_rng(5)
        x = rng.uniform(40, 120, 30); y = 2.2 * x + 30 + rng.normal(0, 15, 30)
        sc = ax.scatter(x, y, color=ACC, s=50); hide(sc)
        b1, b0 = np.polyfit(x, y, 1)
        xs = np.linspace(40, 120, 50)
        ln, = ax.plot(xs, b0 + b1 * xs, color=ACC2, lw=3); hide(ln)
        note = ax.text(44, 300, "Label the axes, add a title and units", color=GOOD, fontsize=17)
        hide(note)
        return [lambda p: rv(sc, p, 0, 0.5),
                lambda p: rv(ln, p, 0, 0.5),
                lambda p: rv(note, p, 0, 0.4)], narr
    return build


SCENES = {
 "computers": [
  ("title", lambda: b_title("Computer Literacy and Git", "Files, the command line and version control",
     ["Welcome. Before you write machine learning code, you need three practical skills: working with files, using the command line, and version control.",
      "We will cover each one in this short lesson."])),
  ("files", lambda: b_bullets("Step 1: Files and folders", [
     "A project is a folder that holds code, data and results",
     "Keep raw data separate from cleaned data",
     "Use short names with no spaces, such as sales_2026.csv",
     "A file path tells the computer exactly where a file lives"],
     ["First, files and folders. A project is simply a folder that holds everything it needs.",
      "Keep raw data separate from cleaned data, so you never lose the original.",
      "Use short names with no spaces, such as sales underscore 2026 dot c s v.",
      "A file path tells the computer exactly where a file lives."])),
  ("cli", lambda: b_code("Step 2: The command line", [
     [("# move into your project folder", MUTED), ("$ cd ml_project", ACC)],
     [("# list what is inside", MUTED), ("$ ls", ACC), ("data  notebooks  train.py", GOOD)],
     [("# run a script, then install a library", MUTED), ("$ python train.py", ACC), ("$ pip install numpy", ACC)]],
     ["Step two: the command line. You type commands instead of clicking.",
      "cd changes folder, and ls lists the files inside it.",
      "Python runs your scripts, and pip installs libraries such as NumPy."])),
  ("git", lambda: b_bullets("Step 3: Git keeps the history", [
     "Git records every change to your project",
     "A commit is a saved snapshot with a short message",
     "git status shows what has changed",
     "git log shows the history of commits",
     "Branches let you try an idea without breaking main work"],
     ["Step three: Git, which is version control.",
      "Git records every change to your project.",
      "A commit is a saved snapshot, with a message that explains why.",
      "git status shows what has changed, and git log shows the history.",
      "Branches let you try ideas safely, without breaking the main work.",
      "Five habits now will save you hours later."])),
  ("workflow", lambda: b_code("Step 4: A first Git workflow", [
     [("$ git init", ACC), ("Initialized empty Git repository", GOOD)],
     [("$ git add train.py", ACC), ("$ git commit -m \"Add first model\"", ACC), ("[main 3f2a1c] Add first model", GOOD)],
     [("$ git log --oneline", ACC), ("3f2a1c Add first model", GOOD)]],
     ["git init starts tracking a folder.",
      "git add stages a file, and commit saves it with a message.",
      "git log shows the history."])),
 ],
 "python": [
  ("title", lambda: b_title("Python Programming", "The language of data and machine learning",
     ["Python is a readable language, and it is the main tool for data and AI.",
      "Let's learn the basics you need first."])),
  ("vars", lambda: b_code("Variables and types", [
     [("# variables store values", MUTED), ("name = \"Asha\"", ACC), ("age = 29", ACC), ("height_m = 1.62", ACC)],
     [("# print shows a value", MUTED), ("print(name, age)", ACC), ("Asha 29", GOOD)],
     [("# types: int, float, str, bool", MUTED), ("print(type(height_m))", ACC), ("<class 'float'>", GOOD)]],
     ["A variable stores a value. A name is text, and an age is a whole number.",
      "print shows a value on screen.",
      "Python knows types such as int, float, str and bool."])),
  ("loops", lambda: b_code("Lists, loops and functions", [
     [("# a list holds many values", MUTED), ("scores = [72, 85, 90]", ACC)],
     [("# a loop repeats a step", MUTED), ("for s in scores:", ACC), ("    print(s * 2)", ACC), ("144 / 170 / 180", GOOD)],
     [("# a function packages steps", MUTED), ("def average(values):", ACC),
      ("    return sum(values) / len(values)", ACC), ("print(average(scores))", ACC), ("82.33", GOOD)]],
     ["A list holds many values.",
      "A for loop repeats a step for each item in a list.",
      "A function packages steps you can reuse."])),
  ("libs", lambda: b_bullets("Libraries: tools written by others", [
     "NumPy: fast arrays and maths",
     "pandas: tables of data, like spreadsheets in code",
     "Matplotlib: charts and plots",
     "scikit-learn: machine learning models"],
     ["Most real work uses libraries, which are tools written by others.",
      "NumPy gives fast arrays and maths.",
      "pandas gives you tables, like spreadsheets in code.",
      "Matplotlib draws charts, and scikit-learn trains machine learning models."])),
  ("habits", lambda: b_bullets("Good habits", [
     "Write small functions with clear names",
     "Add comments that explain why, not what",
     "Test each step with a small example",
     "Run code in order and keep notebooks tidy"],
     ["Good habits make your work reliable.",
      "Write small functions with clear names.",
      "Add comments that explain why, not what.",
      "Test each step with a small example.",
      "Run your code in order, and keep your notebooks tidy."])),
 ],
 "pydata": [
  ("title", lambda: b_title("NumPy, pandas and Matplotlib", "The three libraries behind almost every data project",
     ["NumPy stores numbers in arrays, which are fast and support maths on whole grids.",
      "pandas handles tables, and Matplotlib draws charts."])),
  ("numpy", lambda: b_bullets("NumPy: arrays", [
     "An array is a fast grid of numbers",
     "An operation applies to every element at once",
     "Broadcasting stretches a small array to match a larger one"],
     ["An array is a grid of numbers, and it is fast.",
      "An operation such as multiply applies to every element at once.",
      "Broadcasting stretches a small array to match a larger one.",
      "We will see that next."])),
  ("broadcast", lambda: b_broadcast(
     ["Here is broadcasting. Take a column of three numbers, and a row of four numbers.",
      "Adding them gives a grid of twelve results, with no loops in your code.",
      "NumPy stretches the smaller array automatically to match."])),
  ("pandas", lambda: b_code("pandas: tables", [
     [("import pandas as pd", ACC), ("df = pd.read_csv(\"houses.csv\")", ACC)],
     [("df.head()", ACC), ("   area  price  rooms", GOOD), ("0    50    120      2", GOOD), ("1    80    210      3", GOOD)],
     [("df.describe()", ACC), ("# count, mean, min and max for each column", MUTED)]],
     ["pandas stores data in a table called a DataFrame. You load a file with read_csv.",
      "head shows the first rows, so you can check the data quickly.",
      "describe gives summary statistics for each column."])),
  ("plot", lambda: b_fit(
     ["Matplotlib turns numbers into charts. Each dot here is one house.",
      "A line through the dots shows the trend.",
      "Good charts have labels, a title and units, so others can read them."])),
 ],
 "cleaning": [
  ("title", lambda: b_title("Data Cleaning and Exploration", "Turn messy data into something you can trust",
     ["Models learn from whatever data they receive, including the mistakes.",
      "Missing values, duplicates and typos are very common.",
      "Cleaning often takes longer than the modelling itself.",
      "Let's look at the most common steps."])),
  ("count", lambda: b_bars(
     ["Start by counting the missing values in each column. The orange bars show the gaps.",
      "After cleaning, every column is complete."])),
  ("box", lambda: b_box(
     ["Next, look for outliers, which are unusually extreme values.",
      "A box plot shows the middle half of the data as a box, with outliers as dots beyond the whiskers.",
      "Check each outlier before you remove it. It may be a real event, or a typing error."])),
  ("code", lambda: b_code("Cleaning in code", [
     [("df.isna().sum()", ACC), ("age      12", GOOD), ("income    5", GOOD)],
     [("df = df.drop_duplicates()", ACC), ("df['city'] = df['city'].str.strip()", ACC)],
     [("df['age'] = df['age'].fillna(df['age'].median())", ACC), ("# the median resists outliers", MUTED)]],
     ["Count missing values with isna and sum.",
      "Remove duplicate rows, and tidy text such as extra spaces.",
      "Fill gaps with a sensible value, such as the median. The median is less affected by outliers than the mean."])),
  ("checklist", lambda: b_bullets("Cleaning checklist", [
     "Check the type and unit of each column",
     "Count and handle missing values",
     "Remove duplicates",
     "Inspect outliers before deciding",
     "Record every change you make"],
     ["Here is a checklist you can reuse on every project.",
      "Check the type and unit of each column.",
      "Count and handle missing values.",
      "Remove duplicates.",
      "Inspect outliers before deciding what to do.",
      "Record every change you make, so the work can be repeated."])),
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
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(VID, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    names = []
    for key, mk in SCENES[topic]:
        name = f"{topic}_{key}"
        run_scene(fig, name, mk(), mode)
        names.append(name)
    if mode == "full":
        concat(topic, names)


if __name__ == "__main__":
    main()
