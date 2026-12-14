"""Is the forecast right? Compresses a model that was already measured at other sizes, without tuning, and compares forecast and reality.

    python tests/sizes.py MODEL-FOLDER 4.5 7 [maths python ...]

The normal result of the model is not touched: the other versions go to a folder of their own and are deleted after the test.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from tany import score, steps


class Other(steps.Job):
    """Uses the statistics of the model, but keeps its own layers, words and results."""
    side = None

    def path(self, name):
        if self.side and name.split("/")[0] in ("core", "words.pt", "tuned.pt", "results"):
            return os.path.join(self.dir, self.side, name)
        return super().path(name)


if __name__ == "__main__":
    times = [float(x) for x in sys.argv[2:] if x.replace(".", "").isdigit()]
    parts = [x for x in sys.argv[3:] if x in score.PARTS]             # more tests, besides the next-word comparison
    rows = []
    for t in times:
        j = Other(sys.argv[1])
        ref = j.path("results/original.pt")
        j.side = f"size-{t:g}"
        os.makedirs(j.path("results"), exist_ok=True)
        shutil.copy(ref, j.path("results/original.pt"))
        out = j.path("results/x.tithe")
        s = j.compress(t)
        n = j.write(out)
        o = score.run(out, j, ("text", *parts))
        r = o["text"]
        f = j.prepare()["fit"]
        w = {k: int(f["mask"][f["kind"] == i].sum()) for i, k in enumerate(("chat", "coding", "text", "own files"))}         # the forecast is for this mix
        real = sum(w[k] * r[k]["kl"] for k in r) / sum(w[k] for k in r)
        rows.append((t, s["bytes"] / 1e6, n / 1e6, steps.real(s["loss"]), real, r, [f"{k} {v['right']}/{v['n']}" for p in parts for k, v in o[p].items()]))
        torch.cuda.empty_cache()
        shutil.rmtree(os.path.join(j.dir, j.side), ignore_errors=True)
    print("\nsmaller   forecast MB   real MB   forecast loss   real loss   same next word")
    for t, a, b, c, d, r, more in rows:
        print(f"{t:6g}x {a:12.0f} {b:9.0f} {c:15.4f} {d:11.4f}   " + ", ".join([f"{k} {100 * x['same']:.1f}%" for k, x in r.items()] + more))
