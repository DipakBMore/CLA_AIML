import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage0_videos import b_title, b_bullets, b_code, head, hide
from lecture_video import axes, T, rv, run_scene, W, H, OUT, BG, FG, ACC, ACC2, MUTED, GOOD, WARN

VID = "/home/claude/learning_studio/videos"
A = np.array([[1, 2], [3, 4]], float)
B = np.array([[0, 1], [1, 0]], float)


def b_rowcol(narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, "Multiplying matrices: row times column")
        Ax, Ay = [0.10, 0.20], [0.62, 0.45]
        Bx, By = [0.36, 0.46], [0.62, 0.45]
        Rx = [0.66, 0.76]
        fig.text(0.14, 0.75, "A", fontsize=22, color=ACC, ha="center")
        fig.text(0.41, 0.75, "B", fontsize=22, color=ACC, ha="center")
        fig.text(0.71, 0.75, "A × B", fontsize=22, color=ACC, ha="center")
        base = [T(fig, Ax[j], Ay[i], str(int(A[i, j])), size=34, ha="center") for i in range(2) for j in range(2)]
        base += [T(fig, Bx[j], By[i], str(int(B[i, j])), size=34, ha="center") for i in range(2) for j in range(2)]
        ops = [T(fig, 0.31, 0.53, "×", size=34, ha="center"), T(fig, 0.61, 0.53, "=", size=34, ha="center")]
        # highlight overlays: row 1 of A and column 1 of B
        hl = [T(fig, Ax[j], Ay[0], str(int(A[0, j])), size=34, color=ACC2, ha="center") for j in range(2)]
        hl += [T(fig, Bx[0], By[i], str(int(B[i, 0])), size=34, color=GOOD, ha="center") for i in range(2)]
        comp = T(fig, 0.06, 0.2, "Row 1 of A times column 1 of B:  1×0 + 2×1 = 2", size=24, color=GOOD)
        res = [T(fig, Rx[j], By[i], str(int(v)), size=34, ha="center")
               for i, row in enumerate([[2, 1], [4, 3]]) for j, v in enumerate(row)]
        note = T(fig, 0.06, 0.08, "Every entry works the same way: row of A, column of B, multiply and add.", size=20, color=MUTED)
        return [lambda p: [rv(b, p, 0, 0.5) for b in base + ops],
                lambda p: [rv(h, p, 0, 0.4) for h in hl] + [rv(comp, p, 0.2, 0.7)],
                lambda p: [rv(r, p, 0, 0.5) for r in res] + [rv(note, p, 0.5, 0.9)]], narr
    return build


def b_morph(narr):
    def build(fig):
        fig.clf(); fig.set_facecolor(BG); head(fig, "What a matrix does to space")
        ax = axes(fig, [0.05, 0.10, 0.55, 0.68], "", "", "", visible=False)
        ax.set_visible(True); ax.set_xlim(-10, 10); ax.set_ylim(-22, 22)
        ax.set_xticks([]); ax.set_yticks([])
        t = np.linspace(-3, 3, 40)
        lines = []
        for n in range(-3, 4):
            for xs, ys in [(np.full_like(t, n), t), (t, np.full_like(t, n))]:
                ln, = ax.plot(xs, ys, color=ACC, lw=1.2, alpha=0.8); lines.append((ln, xs, ys))
        I = np.eye(2)

        def update(p):
            M = I + p * (A - I)
            for ln, xs, ys in lines:
                X = M[0, 0] * xs + M[0, 1] * ys
                Y = M[1, 0] * xs + M[1, 1] * ys
                ln.set_data(X, Y)
            fig.canvas.draw_idle()

        cols = [T(fig, 0.66, 0.66, "Column 1 = where (1, 0) lands: (1, 3)", size=22, color=ACC2),
                T(fig, 0.66, 0.52, "Column 2 = where (0, 1) lands: (2, 4)", size=22, color=GOOD),
                T(fig, 0.66, 0.36, "A moves every point this way at once.", size=22, color=FG)]
        return [lambda p: update(0.0),
                lambda p: update(p),
                lambda p: (update(1.0), [rv(c, p, 0, 0.5) for c in cols])], narr
    return build


SCENES = [
 ("title", lambda: b_title("Matrices in Detail", "Tables of numbers that transform data",
    ["A matrix is a table of numbers. It can add, scale, multiply and transform data.",
     "Let's see how each operation works, step by step."])),
 ("basics", lambda: b_bullets("What a matrix is", [
    "Rows run across, columns run down",
    "An m by n matrix has m rows and n columns",
    "The entry in row i, column j is written aij",
    "Addition and scaling work entry by entry"],
    ["A matrix has rows running across and columns running down.",
     "An m by n matrix has m rows and n columns.",
     "The entry in row i, column j is written a i j.",
     "Addition and scaling work entry by entry.",
     "Multiplication is different, and it is where the real power comes from."])),
 ("rowcol", lambda: b_rowcol(
    ["Here are two matrices, A and B.",
     "To get an entry of A times B, take a row of A and a column of B. Multiply matching entries, then add.",
     "Doing this for every position gives the full product."])),
 ("morph", lambda: b_morph(
    ["Start with a grid of space, unchanged.",
     "Now apply the matrix. The grid bends and stretches as the matrix moves each point.",
     "The columns tell you where the basic arrows land."])),
 ("code", lambda: b_code("Matrices in code", [
    [("import numpy as np", ACC), ("A = np.array([[1, 2], [3, 4]])", ACC), ("B = np.array([[0, 1], [1, 0]])", ACC)],
    [("print(A @ B)", ACC), ("[[2 1]", GOOD), (" [4 3]]", GOOD)],
    [("print(A.T)", ACC), ("[[1 3]", GOOD), (" [2 4]]", GOOD)]],
    ["Define the two matrices in NumPy.",
     "The at sign multiplies them, giving the row-times-column results.",
     "The dot T gives the transpose, with rows and columns swapped."])),
]


def main():
    mode = sys.argv[1]
    os.makedirs(VID, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    names = []
    for key, mk in SCENES:
        name = f"mx_{key}"
        run_scene(fig, name, mk(), mode)
        names.append(name)
    if mode == "full":
        lst = f"{OUT}/matrices_concat.txt"
        with open(lst, "w") as f:
            for n in names:
                f.write(f"file '{OUT}/{n}.mp4'\n")
        final = f"{VID}/matrices.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                        "-c", "copy", final + ".part.mp4"], check=True)
        os.replace(final + ".part.mp4", final)
        print("final", final, flush=True)


if __name__ == "__main__":
    main()
