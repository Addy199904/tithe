"""Answers of a model that does not fit the card are written layer by layer. They must be the same as a normal run's.

The made-up models fit the card, so they can be run both ways: normally (the whole model on the card) and as if they did not fit.
"""
import os
import shutil
import sys
import tempfile
import time
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
warnings.filterwarnings("ignore")
import tany  # noqa: F401, sets up the library path

import families
from pipeline import tokenizer
from tany import score
from tany.run import Original


def one(kind, asks, new=48):
    d = tempfile.mkdtemp(prefix="tany-lw-")
    try:
        families.make(kind, d, vocab_size=1216, max_position_embeddings=2048)
        tokenizer(d)
        R = Original(d)
        t0 = time.time()
        a = score.write(R, asks, new, None, most=new)          # random models never finish: the same length both ways
        t1 = time.time()
        R.m = None                                  # as if it did not fit: layer by layer
        b = score.write(R, asks, new, None)
        t2 = time.time()
        same = sum(x == y for x, y in zip(a, b))
        words = [len(R.tok.encode(x).ids) for x in a]
        ok = same == len(asks)
        print(f"{kind:10s} {'ok ' if ok else 'BAD'} {same} of {len(asks)} answers the same, {min(words)} to {max(words)} words each; "
              f"normal {t1 - t0:.1f} s, layer by layer {t2 - t1:.1f} s", flush=True)
        for x, y in zip(a, b):
            if x != y:
                n = next(i for i in range(min(len(x), len(y))) if x[i] != y[i]) if x[:min(len(x), len(y))] != y[:min(len(x), len(y))] else min(len(x), len(y))
                print(f"           first difference after {n} characters: {x[n:n + 30]!r} / {y[n:n + 30]!r}")
        return ok
    except Exception as x:
        print(f"{kind:10s} FAILED {type(x).__name__}: {str(x)[:400]}", flush=True)
        traceback.print_exc()
        return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    asks = score.questions()
    r = [one(k, asks) for k in sys.argv[1:] or ["llama", "olmoe", "qwen3_moe", "gemma3_text"]]
    print(sum(r), "of", len(r), "models write the same answers layer by layer")
