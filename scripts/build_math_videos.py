import os, sys, subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage0_videos import b_code
from lecture_video import run_scene, W, H, OUT, BG, ACC, FG, GOOD, MUTED
import matrix_video as MV

VID = "/home/claude/learning_studio/videos"

WORKED = {
 "linalg": ("Worked example: dot product", [
    [("Problem: a = [1, 2] and b = [3, 4]", ACC), ("Find the dot product a . b", ACC)],
    [("Step 1: multiply matching entries", FG), ("1 x 3 = 3     2 x 4 = 8", FG)],
    [("Step 2: add the results", FG), ("3 + 8 = 11", FG)],
    [("Answer: a . b = 11", GOOD)]],
    ["Here is a worked example. Find the dot product of a and b.",
     "Step one: multiply the matching entries. One times three is three, and two times four is eight.",
     "Step two: add them. Three plus eight is eleven.",
     "So the answer is eleven."]),
 "calc": ("Worked example: a derivative", [
    [("Problem: f(x) = 3x^2 + 2x", ACC), ("Find the slope at x = 1", ACC)],
    [("Step 1: differentiate term by term", FG), ("d/dx (3x^2) = 6x     d/dx (2x) = 2", FG)],
    [("Step 2: so f'(x) = 6x + 2", FG)],
    [("Step 3: at x = 1, f'(1) = 6 + 2 = 8", FG), ("Answer: the slope is 8", GOOD)]],
    ["Worked example: find the slope of three x squared plus two x, at x equals 1.",
     "Step one: differentiate each term. The derivative of three x squared is six x, and of two x is two.",
     "Step two: so the derivative is six x plus two.",
     "Step three: at x equals one, that is six plus two, which is eight. The slope is eight."]),
 "prob": ("Worked example: Bayes' rule", [
    [("Problem: 1% of people have a disease.", ACC), ("The test catches 90% of cases and gives", ACC), ("5% false alarms. A test is positive.", ACC), ("What is P(disease | positive)?", ACC)],
    [("Step 1: P(disease and +) = 0.01 x 0.90 = 0.009", FG)],
    [("Step 2: P(healthy and +) = 0.99 x 0.05 = 0.0495", FG)],
    [("Step 3: P(disease | +) = 0.009 / (0.009 + 0.0495)", FG)],
    [("Answer: about 0.154. Only about 15% of", GOOD), ("positive results are true cases.", GOOD)]],
    ["Worked example with Bayes' rule. One percent of people have a disease, and a test is positive.",
     "Step one: the chance of having the disease and testing positive is nought point nought one times nought point nine, which is nought point nought nought nine.",
     "Step two: the chance of being healthy and testing positive is nought point nine nine times nought point nought five, which is about nought point nought four nine five.",
     "Step three: divide the first by the sum of both.",
     "The answer is about fifteen percent. Most positive results are false alarms, because the disease is rare."]),
 "dist": ("Worked example: a normal probability", [
    [("Problem: heights are normal, mean 170, sd 10", ACC), ("Find P(height > 180)", ACC)],
    [("Step 1: standardise: z = (180 - 170) / 10 = 1", FG)],
    [("Step 2: look up P(Z > 1) in a normal table", FG)],
    [("Answer: about 0.159, so about 16% are", GOOD), ("taller than 180 cm", GOOD)]],
    ["Worked example: heights are normal, with mean one seventy and standard deviation ten. Find the chance of being taller than one eighty.",
     "Step one: standardise the value. One eighty minus one seventy is ten, divided by ten, which gives z equals one.",
     "Step two: look up the chance that Z is greater than one in a normal table.",
     "The answer is about fifteen point nine percent."]),
 "stats": ("Worked example: confidence interval", [
    [("Problem: data = [4, 8, 6, 5, 7]", ACC), ("Find a 95% confidence interval for the mean", ACC)],
    [("Step 1: mean = 30 / 5 = 6", FG)],
    [("Step 2: sample sd = sqrt(10 / 4) = 1.581", FG)],
    [("Step 3: standard error = 1.581 / sqrt(5) = 0.707", FG)],
    [("Step 4: 6 +/- 1.96 x 0.707 = 6 +/- 1.39", FG)],
    [("Answer: the 95% interval is (4.61, 7.39)", GOOD)]],
    ["Worked example: five values, with a mean of six.",
     "Step one: the mean is thirty divided by five, which is six.",
     "Step two: the sample standard deviation is the square root of ten over four, about one point five eight.",
     "Step three: divide by the square root of five to get the standard error, about nought point seven.",
     "Step four: the interval is six plus or minus one point three nine.",
     "With only five values a t value would be wider, but the steps are the same."]),
 "optim": ("Worked example: two gradient steps", [
    [("Problem: loss (w - 3)^2, start w = 0", ACC), ("learning rate 0.1", ACC)],
    [("Step 1: gradient = 2 (w - 3) = 2 (0 - 3) = -6", FG), ("w = 0 - 0.1 x (-6) = 0.6", FG)],
    [("Step 2: gradient = 2 (0.6 - 3) = -4.8", FG), ("w = 0.6 - 0.1 x (-4.8) = 1.08", FG)],
    [("Answer: after two steps w = 1.08,", GOOD), ("closer to the minimum at w = 3", GOOD)]],
    ["Worked example: gradient descent on a loss of w minus three squared. Start at zero, with a learning rate of nought point one.",
     "Step one: the gradient is minus six. So w moves from zero to nought point six.",
     "Step two: the gradient is minus four point eight, so w moves to one point zero eight.",
     "After two steps, w is closer to the minimum at three."]),
 "matrices": ("Worked example: solve A x = b", [
    [("Problem: x + 2y = 5 and 3x + 4y = 11", ACC)],
    [("Step 1: from the first equation, x = 5 - 2y", FG)],
    [("Step 2: substitute: 3(5 - 2y) + 4y = 11", FG), ("15 - 6y + 4y = 11, so -2y = -4 and y = 2", FG)],
    [("Step 3: x = 5 - 2(2) = 1", FG)],
    [("Answer: x = 1, y = 2.", GOOD), ("Check: 1 + 4 = 5 and 3 + 8 = 11", GOOD)]],
    ["Worked example: solve two equations, which is the same as solving A x equals b.",
     "Step one: rearrange the first equation to get x in terms of y.",
     "Step two: substitute into the second equation, and solve for y, which gives two.",
     "Step three: x is five minus four, which is one.",
     "The answer is x equals one and y equals two. Check both equations."]),
}

ORDER = {
 "linalg": ["s1linalg_title", "s1linalg_basics", "s1linalg_arrows", "wk_linalg", "s1linalg_code"],
 "calc": ["s1calc_title", "s1calc_slope", "s1calc_gradient", "wk_calc", "s1calc_code"],
 "prob": ["s1prob_title", "s1prob_rules", "s1prob_dice", "wk_prob", "s1prob_code"],
 "dist": ["s1dist_title", "s1dist_normal", "s1dist_shapes", "wk_dist", "s1dist_code"],
 "stats": ["s1stats_title", "s1stats_clt", "s1stats_ci", "wk_stats", "s1stats_code"],
 "optim": ["s1optim_title", "s1optim_path", "s1optim_lr", "wk_optim", "s1optim_code"],
 "matrices": ["mx_title", "mx_basics", "mx_rowcol", "mx_morph", "wk_matrices", "mx_code"],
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
    only = sys.argv[1:] or list(ORDER)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    for topic in only:
        if topic == "matrices":
            for key, mk in MV.SCENES:
                if not os.path.exists(f"{OUT}/mx_{key}.mp4"):
                    run_scene(fig, f"mx_{key}", mk(), "full")
        else:
            pass
        wk = f"wk_{topic}"
        if not os.path.exists(f"{OUT}/{wk}.mp4"):
            title, groups, narr = WORKED[topic][0], WORKED[topic][1], WORKED[topic][2]
            run_scene(fig, wk, b_code(title, groups, narr), "full")
        concat(topic, ORDER[topic])


if __name__ == "__main__":
    main()
