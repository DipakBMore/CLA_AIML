import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage0_videos import b_title as _b_title, b_bullets, b_code, head, hide

def b_title(title, sub, narr):
    return _b_title(title, sub, narr if len(narr) >= 2 else narr + ["Here is the key idea."])
from lecture_video import rv, run_scene, W, H, OUT, BG, FG, ACC, ACC2, MUTED, GOOD, WARN
VID = "/home/claude/learning_studio/videos"

def b_lines(title, lines, narr):
    """One line of text (a formula or result) appears per narration sentence."""
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, title)
        texts = []
        for k, ln in enumerate(lines):
            t = fig.text(0.08, 0.78 - k * 0.1, ln, color=FG if k % 2 == 0 else GOOD, fontsize=22, ha="left")
            t.set_alpha(0); texts.append(t)
        return [lambda p, t=t: rv(t, p, 0, 0.4) for t in texts], narr
    return build

def concat(name, scene_names):
    lst = f"{OUT}/{name}_concat.txt"
    with open(lst, "w") as f:
        for n in scene_names:
            f.write(f"file '{OUT}/{n}.mp4'\n")
    final = f"{VID}/{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", final + ".part.mp4"], check=True)
    os.replace(final + ".part.mp4", final)
    print("final", final, flush=True)

NEW19 = {
 "eigen": [
  ("title", lambda: b_title("Eigenvalues and Eigenvectors", "Directions a matrix only stretches",
     ["Most vectors change direction when a matrix acts on them.",
      "Eigenvectors keep their direction, and only their length changes."])),
  ("worked", lambda: b_lines("Worked example: A = [[2, 1], [1, 2]]", [
     "A times (1, 1) = (3, 3) = 3 times (1, 1)",
     "So (1, 1) is an eigenvector with eigenvalue 3.",
     "A times (1, minus 1) = (1, minus 1)",
     "So (1, minus 1) is an eigenvector with eigenvalue 1."],
     ["Multiply A by the vector one, one. You get three, three, which is three times one, one.",
      "So one, one is an eigenvector, with eigenvalue three.",
      "Now try one, minus one. The result is one, minus one, unchanged.",
      "So that is an eigenvector with eigenvalue one."])),
  ("pca", lambda: b_bullets("Why this matters: PCA", [
     "Eigenvalues 3 and 1 measure the spread in two directions",
     "The first direction keeps 3 / (3 + 1) = 75% of the spread",
     "PCA keeps the strong directions and drops the weak ones"],
     ["Eigenvalues three and one measure the spread along two directions.",
      "The first direction keeps three quarters of the spread.",
      "PCA keeps the strong directions and drops the weak ones, to compress data."])),
  ("code", lambda: b_code("Eigenvalues in code", [
     [("values, vectors = np.linalg.eig(A)", ACC)],
     [("eigenvalues: [3. 1.]", GOOD)],
     [("check A v = λ v: True", GOOD)]],
     ["NumPy computes the eigenvalues and eigenvectors in one call.",
      "The eigenvalues are three and one.",
      "The check confirms that A times v equals lambda times v."])),
 ],
 "info": [
  ("title", lambda: b_title("Entropy and Cross-Entropy", "Measuring uncertainty and the classification loss",
     ["Entropy measures uncertainty. Cross-entropy is the loss used to train classifiers."])),
  ("entropy", lambda: b_lines("Entropy of a coin", [
     "Fair coin, p = 0.5: entropy = 1.000 bit",
     "Biased coin, p = 0.9: entropy = 0.469 bits",
     "Certain coin, p = 1.0: entropy = 0 bits"],
     ["A fair coin is the most uncertain, with one bit of entropy.",
      "A coin that lands heads nine times in ten has 0.469 bits.",
      "A coin that always lands heads has no uncertainty at all."])),
  ("loss", lambda: b_lines("Cross-entropy loss", [
     "Loss = minus ln(p), where p is the predicted probability of the true class",
     "p = 0.8 gives loss 0.223",
     "p = 0.2 gives loss 1.609"],
     ["The loss is minus the natural log of the predicted probability for the true class.",
      "A confident correct prediction gives a small loss, 0.223.",
      "A confident wrong prediction gives a large loss, 1.609."])),
  ("kl", lambda: b_bullets("KL divergence", [
     "KL(q || p) is the extra cost of using p when the truth is q",
     "Example: q = (0.5, 0.5), p = (0.9, 0.1) gives 0.511",
     "It is not symmetric: swapping gives 0.368"],
     ["KL divergence is the extra cost of using a predicted distribution when the truth is different.",
      "For these two distributions it is 0.511.",
      "Swapping the roles gives 0.368, so KL is not symmetric."])),
 ],
 "imbal": [
  ("title", lambda: b_title("Class Imbalance", "When one class is rare",
     ["Rare events such as fraud are easy to miss, and accuracy hides the problem."])),
  ("trap", lambda: b_lines("1000 transactions, 50 fraud", [
     "Always 'not fraud': accuracy = 950 / 1000 = 95%",
     "Recall for fraud = 0 / 50 = 0"],
     ["A model that always says not fraud is right 95% of the time.",
      "But it catches none of the 50 frauds, so its recall is zero."])),
  ("methods", lambda: b_bullets("Three ways to handle it", [
     "Class weights: rare errors cost more",
     "Oversampling: copy rare rows, training rows only",
     "Undersampling: drop common rows, at the cost of information"],
     ["Class weights make mistakes on the rare class cost more.",
      "Oversampling copies rare rows, but only in the training set.",
      "Undersampling drops common rows, which can lose information."])),
  ("weights", lambda: b_lines("Balanced class weights", [
     "weight = n / (2 times count)",
     "Fraud: 1000 / (2 times 50) = 10",
     "Legitimate: 1000 / (2 times 950) = 0.526"],
     ["The balanced weight is the total count divided by two times the class count.",
      "Fraud gets a weight of ten.",
      "Legitimate transactions get about zero point five two six."])),
  ("code", lambda: b_code("Class weights in code", [
     [("LogisticRegression(class_weight='balanced')", ACC)],
     [("plain model: recall 0.879", WARN)],
     [("balanced: recall 0.939, accuracy 0.977", GOOD)]],
     ["Adding class weights in scikit-learn is one argument.",
      "The plain model finds 88% of frauds.",
      "With balanced weights, it finds 94%, at a small cost in accuracy."])),
 ],
 "baseline": [
  ("title", lambda: b_title("Baselines and Learning Curves", "Is my score actually good?",
     ["A score means little until you compare it with a simple baseline."])),
  ("baseline", lambda: b_lines("The baseline", [
     "Always the most common digit: accuracy 0.102",
     "Our model: validation accuracy 0.913"],
     ["For ten digit classes, always guessing the most common digit scores about ten percent.",
      "Our model scores about ninety one percent on validation data."])),
  ("curve", lambda: b_lines("Reading a learning curve", [
     "Training accuracy: 1.000 at every size",
     "Validation accuracy: 0.794, 0.853, 0.913, 0.914",
     "Large gap, and it levels off: more data of this kind helps little"],
     ["Training accuracy stays at one hundred percent.",
      "Validation accuracy rises with more data, then levels off near ninety one percent.",
      "A large gap that levels off means high variance, and more data of this kind helps little."])),
  ("code", lambda: b_code("Learning curve in code", [
     [("learning_curve(LogisticRegression(), X, y, cv=5)", ACC)],
     [("train size 1437: validation 0.914", GOOD)]],
     ["The learning curve function trains at several sizes and scores each one.",
      "At the full size, validation accuracy is about 0.91."])),
 ],
}

EXT19 = {
 "linalg": [
  ("title", lambda: b_title("New: Projections and Least Squares", "The geometry behind linear regression",
     ["A projection finds the closest point to a vector along a direction."])),
  ("worked", lambda: b_lines("Projection of b = (3, 3) onto a = (2, 1)", [
     "a dot b = 9 and a dot a = 5",
     "proj = (9 / 5) times (2, 1) = (3.6, 1.8)",
     "The leftover (minus 0.6, 1.2) is perpendicular to a"],
     ["Take the dot product of a and b, which is nine, and of a with itself, which is five.",
      "The projection is nine fifths times a, which gives three point six, one point eight.",
      "The leftover part is perpendicular to a, which is exactly what least squares uses."])),
 ],
 "prob": [
  ("title", lambda: b_title("New: Expectation and Variance", "The average and the spread of a random variable",
     ["Expectation is the long-run average. Variance measures the spread."])),
  ("worked", lambda: b_lines("One fair die", [
     "E[X] = (1 + 2 + 3 + 4 + 5 + 6) / 6 = 3.5",
     "E[X squared] = 91 / 6 = 15.167",
     "Var = 15.167 minus 3.5 squared = 2.917"],
     ["The expected value of a fair die is three and a half.",
      "The average of the squares is fifteen point one six seven.",
      "So the variance is fifteen point one six seven minus three point five squared, which is two point nine one seven."])),
 ],
 "dist": [
  ("title", lambda: b_title("New: The Bernoulli Distribution", "One yes or no trial",
     ["Every classification label is a Bernoulli outcome."])),
  ("worked", lambda: b_lines("Bernoulli with p = 0.3", [
     "P(X = 1) = p = 0.3, P(X = 0) = 0.7",
     "Mean = p = 0.3",
     "Variance = p times (1 minus p) = 0.21"],
     ["A Bernoulli trial succeeds with probability p, here zero point three.",
      "Its mean is p, zero point three.",
      "Its variance is p times one minus p, which is zero point two one."])),
 ],
 "optim": [
  ("title", lambda: b_title("New: Mini-Batch Gradient Descent", "Faster updates with small groups of rows",
     ["Deep learning rarely uses all rows for each update."])),
  ("worked", lambda: b_lines("1000 rows, batches of 32", [
     "One epoch = one pass through all the data",
     "Updates per epoch = ceiling of 1000 / 32 = 32",
     "31 batches of 32 rows, and one batch of 8"],
     ["One epoch is one full pass through the data.",
      "With batches of thirty two, that is thirty two updates.",
      "Thirty one batches have thirty two rows, and the last has eight."])),
 ],
 "stats": [
  ("title", lambda: b_title("New: Covariance and the Central Limit Theorem", "How variables move together, and why averages are normal",
     ["Covariance is the building block of PCA. The Central Limit Theorem explains confidence intervals."])),
  ("cov", lambda: b_lines("Covariance example", [
     "x = (1, 2, 3), y = (2, 4, 7)",
     "Sum of products of deviations = 5.0",
     "cov = 5.0 / (3 minus 1) = 2.5, positive"],
     ["Take x equals one, two, three and y equals two, four, seven.",
      "The products of deviations add up to five.",
      "Dividing by n minus one gives two point five, a positive covariance: they rise together."])),
  ("clt", lambda: b_lines("Central Limit Theorem, a die", [
     "sigma of one die = 1.708",
     "Average of 30 rolls: standard error = 1.708 / square root of 30 = 0.312",
     "The average is close to a bell curve"],
     ["A single die has a standard deviation of about one point seven.",
      "The average of thirty rolls has a standard error of zero point three one.",
      "That average is close to a normal bell curve, even though one die is not."])),
 ],
 "metrics": [
  ("title", lambda: b_title("New: ROC, AUC and Regression Metrics", "Comparing classifiers and numeric predictions",
     ["The ROC curve and AUC compare classifiers across thresholds. MAE and RMSE measure numeric errors."])),
  ("regress", lambda: b_lines("Regression errors", [
     "True values (3, 5, 7, 9), predictions (2.5, 5.5, 6.5, 10)",
     "MAE = 0.625",
     "RMSE = 0.661",
     "R squared = 0.913"],
     ["The true values are three, five, seven and nine. The predictions are close to them.",
      "The mean absolute error is zero point six two five.",
      "The root mean squared error is zero point six six.",
      "R squared is zero point nine one three."])),
 ],
 "cvtune": [
  ("title", lambda: b_title("New: Time-Based Splitting", "Never train on the future",
     ["Shuffled folds are wrong for data ordered in time."])),
  ("split", lambda: b_lines("Twelve months of sales", [
     "Train on months 1 to 9",
     "Test on months 10 to 12",
     "The model never sees the future"],
     ["Train on the first nine months.",
      "Test on months ten to twelve.",
      "The model never sees the future, so the score is honest."])),
 ],
}

def main():
    mode, which = sys.argv[1], sys.argv[2]
    os.makedirs(VID, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    if which in NEW19:
        scenes = NEW19[which]; out = which
    else:
        scenes = EXT19[which]; out = which + "_ext"
    names = []
    for key, mk in scenes:
        n = f"s19{which}_{key}"
        run_scene(fig, n, mk(), mode)
        names.append(n)
    if mode == "full":
        concat(out, names)

if __name__ == "__main__":
    main()
