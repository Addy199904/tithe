"""Does the engine calculate the same as PyTorch?

Without arguments: tiny made-up models of every family the engine knows, with all the special cases (windows, position codes, biases, separate output table).
engine.py FILE.tithe TEXT.pt [rows]: a real model. Share of places in the test texts where the engine chooses the same next word as the PyTorch runner.
TEXT.pt is work/MODEL.PROFILE/text.pt.

PyTorch and the engine run in separate programs, because each wants its own connection to the graphics card.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
warnings.filterwarnings("ignore")
import numpy as np

import tany  # noqa: F401, sets up the library path

ROPE = dict(rope_theta=10000.0, rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=512)
LONG = dict(rope_theta=10000.0, rope_type="longrope", short_factor=[1 + i / 16 for i in range(16)], long_factor=[2 + i for i in range(16)], original_max_position_embeddings=1024)
CASES = {
    "llama": ("llama", {}), "llama, one table": ("llama", dict(tie_word_embeddings=True, rope_parameters=ROPE)), "llama, biases": ("llama", dict(attention_bias=True, mlp_bias=True, rope_parameters=dict(rope_theta=1e4, rope_type="linear", factor=4.0))),
    "mistral": ("mistral", {}), "qwen2": ("qwen2", {}), "qwen2, window": ("qwen2", dict(use_sliding_window=True, sliding_window=24, max_window_layers=2)), "qwen3": ("qwen3", dict(num_key_value_heads=4)),
    "phi3": ("phi3", {}), "phi3, long": ("phi3", dict(rope_parameters=LONG, partial_rotary_factor=1.0)), "gemma2": ("gemma2", {}), "gemma3": ("gemma3_text", {}), "wide": ("qwen2", dict(hidden_size=608, intermediate_size=1504, num_attention_heads=19, num_key_value_heads=1)),
    "olmo2": ("olmo2", {}), "olmoe": ("olmoe", {}), "qwen3_moe": ("qwen3_moe", {}), "olmoe, 25% cut": ("olmoe", dict(remove=.25)),
}


# ---------------------------------------------------------------- PyTorch
def runner(path, exact):
    """exact: 32-bit numbers instead of 16."""
    import torch
    from tany import run
    R = run.Runner(path, "small")
    if exact:
        def get(self, x, a, b):
            if self.x is not x:
                W = self.M.dense()
                self.x, self.y = x, torch.nn.functional.linear(x.reshape(-1, x.shape[-1]).float(), W).view(*x.shape[:-1], W.shape[0])
            y = self.y[..., a:b]
            if b >= self.end:
                self.x = self.y = None
            return y
        run.Box.get, run.DT = get, torch.float32
        for p in R.m.parameters():
            p.data = p.data.float()
    return R


def reference(path, texts, out, rows, exact):
    """What PyTorch chooses at every place of the test texts."""
    import torch
    t = torch.load(texts, weights_only=False)["test"]
    R, top, val, pos = runner(path, exact), [], [], []
    with torch.inference_mode():
        for r in np.linspace(0, len(t["ids"]) - 1, rows).round().astype(int):
            h, i = R.m.get_decoder()(input_ids=t["ids"][r].long().cuda()[None], use_cache=False)[0], torch.nonzero(t["mask"][r][:-1])[:, 0].cuda()
            for j in i.split(256):
                v, k = R.m.get_output_embeddings()(h[:, j])[0].float().topk(4)
                top.append(k.cpu().numpy())
                val.append(v.cpu().numpy())
            pos.append(np.stack([np.full(len(i), r), i.cpu().numpy()], 1))
    np.savez(out, ids=t["ids"].numpy(), top=np.concatenate(top), val=np.concatenate(val), pos=np.concatenate(pos))


def tiny(kind, more, d):
    """Makes and compresses a small model. Saves the scores that PyTorch gives for two texts."""
    import torch

    import families
    import pipeline
    from tany import steps
    remove = more.pop("remove", 0.0)                  # share of the experts to remove
    families.make(kind, d, **{**dict(vocab_size=1216, max_position_embeddings=2048), **more})
    pipeline.tokenizer(d)
    j = steps.Job(d, say=lambda *a, **k: None)
    try:
        shutil.rmtree(j.dir)
        os.makedirs(j.dir)
        j.amount, j.remove = .04, remove
        j.compress(2.2)
        j.write(os.path.join(d, "x.tithe"))
        ids, keep = j.prepare()["test"]["ids"][:2, :300].long().cuda(), j.prepare()["keep"].cuda()
    finally:
        shutil.rmtree(j.dir, ignore_errors=True)
    R, picks = runner(os.path.join(d, "x.tithe"), True), []
    for n, m in R.m.named_modules():                                  # which experts PyTorch chooses: [layer, text, place, k]
        if n.endswith("mlp.gate"):
            m.register_forward_hook(lambda m, i, o: picks.append(o[2].reshape(*ids.shape, -1).sort(-1).values.cpu().numpy()))
    with torch.inference_mode():
        z = R.m(input_ids=ids, use_cache=False).logits.float()[..., keep]
    np.savez(os.path.join(d, "ref.npz"), ids=ids.cpu().numpy(), z=z.cpu().numpy(), **({"picks": np.stack(picks)} if picks else {}))


# ---------------------------------------------------------------- engine
def each(e, ids, want, many):
    """Goes through a text and yields the places in "want"; e.scores then holds the scores there."""
    a, end = 0, max(want) + 1
    while a < end:
        n = min(e.batch, end - a) if many else 1
        e.step(ids[a:a + n], a, False)
        for k in range(a, a + n):
            if k in want:
                e.head(k - a)
                e.wait()
                yield k
        a += n


def check_tiny(d):
    """Mixture of experts: where a score is nearly the same for two experts, the smallest difference in the numbers before can change the choice,
    in any quantized model. The scores must agree where the engine chose the same experts as PyTorch; other choices must stay rare."""
    from tany.engine import Engine
    r, out, good, seen = np.load(os.path.join(d, "ref.npz")), [], True, {}
    ids, ref = r["ids"], r["z"]
    for mode in ("small", "fast"):
        for many in (False, True):
            e = Engine(os.path.join(d, "x.tithe"), mode, batch=48 if many else 128, room=512)
            total = e.placed[0]
            e.log, z, got = [], [], []
            for x in ids:
                z.append([e.scores.copy() for _ in each(e, x, range(len(x)), many)] if many else [(e.scores.copy(), got.append(e.chosen()))[0] if "picks" in r else e.scores.copy() for _ in each(e, x, range(len(x)), many)])
            z, flip = np.stack(z), np.zeros(ids.shape, bool)
            if "picks" in r:
                if many:                                                   # [layer][text, place, k] from the grouped steps
                    per = {}
                    for l, b in e.log:
                        per.setdefault(l, []).append(b)
                    got = np.stack([np.concatenate(v).reshape(*ids.shape, -1) for v in per.values()])
                else:
                    got = np.stack(got).reshape(*ids.shape, -1, r["picks"].shape[-1]).transpose(2, 0, 1, 3)
                flip = (np.sort(got, -1) != r["picks"]).any(-1).any(0)
            e.close()
            seen[mode, many] = z
            if "picks" in r:                     # the same again with half of the experts in main memory: exactly the same numbers
                e = Engine(os.path.join(d, "x.tithe"), mode, batch=48 if many else 128, room=512, experts=total / 2 / (1 << 20))
                far = e.placed[1] / (e.placed[0] + e.placed[1])
                z2 = np.stack([[e.scores.copy() for _ in each(e, x, range(len(x)), many)] for x in ids])
                e.close()
                good &= bool(far > .3 and np.array_equal(z, z2))
                ram = f", {100 * far:.0f}% of the expert bytes in RAM: {'the same' if np.array_equal(z, z2) else 'DIFFERENT by %.4f' % np.abs(z - z2).max()}"
            off, same = (np.abs(z - ref).max(-1) / ref.std())[~flip].max(), (z.argmax(-1) == ref.argmax(-1)).mean()
            out.append(f"{mode} {'many' if many else 'single'} {off:.3f}/{100 * same:.1f}%" + (f"/{100 * flip.mean():.1f}% other experts{ram}" if "picks" in r else ""))
            good &= bool(off < .12 and same > .95 and flip.mean() < .1)     # made-up models have many words that are almost equally likely
    e = Engine(os.path.join(d, "x.tithe"), "fast", room=64)                   # the conversation memory has to grow three times
    z = [e.feed(ids[0, a:b], a).copy() for a, b in ((0, 40), (40, 110), (110, 111), (111, 300))]
    off = np.abs(z[-1] - ref[0, -1]).max() / ref.std()
    good &= bool(off < .12 and e.cap >= 300)
    print(("ok  " if good else "BAD ") + "  ".join(out) + f"  growing {off:.3f}")
    sys.exit(not good)


def check_real(path, ref, mode, many, rows):
    from tany.engine import Engine
    r = {k: v for k, v in np.load(ref).items()}
    e, t, same, off = Engine(path, mode), time.time(), [], []
    if e.mode != mode:
        sys.exit(f"{mode} mode does not fit the card right now")
    texts = np.unique(r["pos"][:, 0])
    for x in texts[np.linspace(0, len(texts) - 1, min(rows, len(texts))).round().astype(int)]:
        want = {int(p): j for j, (y, p) in enumerate(r["pos"]) if y == x}
        for k in each(e, r["ids"][x], want, many):
            j = want[k]
            same.append(e.ids[e.scores.argmax()] == r["top"][j, 0])
            off.append(np.abs(e.scores[e.row[r["top"][j]]] - r["val"][j]).max())
    print(f"{mode:5s} {'many at once' if many else 'word by word'}: same next word as PyTorch at {100 * np.mean(same):.2f}% of {len(same):,} places, scores differ by {np.median(off):.3f} (99% below {np.quantile(off, .99):.3f}), {time.time() - t:.0f} s", flush=True)


def child(*a):
    return subprocess.run([sys.executable, "-X", "utf8", os.path.abspath(__file__), *map(str, a)]).returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--tiny"]:
        tiny(CASES[a[1]][0], CASES[a[1]][1], a[2])
    elif a[:1] == ["--check"]:
        check_tiny(a[1])
    elif a[:1] == ["--reference"]:
        reference(a[1], a[2], a[3], int(a[4]), a[5] == "1")
    elif a[:1] == ["--real"]:
        check_real(a[1], a[2], a[3], a[4] == "1", int(a[5]))
    elif a and a[0].endswith(".tithe"):
        rows, d = int(a[2]) if len(a) > 2 else 8, tempfile.mkdtemp(prefix="tany-")
        for exact in (0, 1):
            if child("--reference", a[0], a[1], os.path.join(d, "ref.npz"), rows, exact):
                sys.exit(1)
            print("\nCompared with the PyTorch runner" + (", calculating with 32-bit numbers:" if exact else ":"), flush=True)
            for mode, many in (("fast", 1), ("small", 1), ("fast", 0), ("small", 0)):
                child("--real", a[0], os.path.join(d, "ref.npz"), mode, many, rows if many or mode == "fast" else min(rows, 2))
        shutil.rmtree(d, ignore_errors=True)
    else:
        good, which = 0, a or list(CASES)
        for k in which:
            d = tempfile.mkdtemp(prefix="tany-")
            print(f"{k:17s} ", end="", flush=True)
            try:
                good += not (child("--tiny", k, d) or child("--check", d))
            except Exception:
                traceback.print_exc()
            shutil.rmtree(d, ignore_errors=True)
        print(good, "of", len(which), "cases agree with PyTorch. Numbers: largest difference of any score, in standard deviations / same next word / places where another expert was chosen (not counted in the first)")
