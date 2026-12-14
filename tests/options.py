"""The options around the compressor, with a tiny made-up model: own code folder, protect list, stored results, and a model that does not fit the card."""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import tany  # noqa: F401, sets up the library path
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

import families
from tany import score, steps, words
from tany.hf import Files, Unsupported

quiet = lambda *a, **k: None
good = []


def check(name, ok, more=""):
    good.append(bool(ok))
    print(f"{'ok ' if ok else 'BAD'} {name} {more}", flush=True)


def tokenizer(path):
    """A small word list for English, code and other languages, so that there is something to drop."""
    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    d = words.table("OpenAssistant_oasst1__data_train.parquet", "text", "lang")
    text = [x for _, x in words.pile(400, 600)] + [t for t, l in zip(d["text"], d["lang"]) if l in ("ru", "es", "de", "zh")][:4000]
    t.train_from_iterator(text, trainers.BpeTrainer(vocab_size=5000, special_tokens=["<pad>", "<s>", "</s>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    t.save(os.path.join(path, "tokenizer.json"))


if __name__ == "__main__":
    top = tempfile.mkdtemp(prefix="tany-")
    d, own, jobs = os.path.join(top, "tiny"), os.path.join(top, "my code"), []
    try:
        os.makedirs(own)
        families.make("llama", d, vocab_size=5024, max_position_embeddings=4096)
        tokenizer(d)
        for f in ("steps.py", "words.py", "codec/trellis.cu"):
            shutil.copy(os.path.join(os.path.dirname(HERE), "tany", f), os.path.join(own, os.path.basename(f).replace(".cu", ".cpp")))
        open(os.path.join(own, "notes.txt"), "w", encoding="utf-8").write("Привет, это датчик температуры. " * 20)

        def job(**k):
            j = steps.Job(d, say=quiet, **k)
            j.amount = .04
            jobs.append(j)
            return j
        try:
            job(code=os.path.join(top, "nothing"))
            check("a missing code folder is refused", False)
        except ValueError as x:
            check("a missing code folder is refused:", True, str(x)[:70])
        shutil.copytree(d, os.path.join(top, "half"))
        os.truncate(os.path.join(top, "half", "model.safetensors"), os.path.getsize(os.path.join(d, "model.safetensors")) // 2)
        try:
            Files(os.path.join(top, "half"))
            check("a half downloaded model is refused", False)
        except Unsupported as x:
            check("a half downloaded model is refused:", True, str(x)[:70])
        j = job()
        s = j.compress(3)
        t = j.prepare()
        check("words are dropped", t["report"]["kept"] < t["report"]["total"], f"{t['report']['total'] - t['report']['kept']} of {t['report']['total']}")
        # ---------------------------------------------- own code
        c = job(code=own)
        k = set(c.prepare()["keep"].tolist())
        used = {i for f in os.listdir(own) for i in c.tok.encode(open(os.path.join(own, f), encoding="utf-8").read(), add_special_tokens=False).ids}
        check("every word of the code folder stays", used <= k, f"{len(used)} words, {len(used - set(t['keep'].tolist()))} of them would have been dropped")
        check("own files are among the sample texts", (c.prepare()["fit"]["kind"] == 3).any())
        # ---------------------------------------------- protect list
        tok = j.tok
        gone = sorted(set(range(tok.get_vocab_size())) - set(t["keep"].tolist()))
        word = next(w for i in gone for w in [tok.decode([i]).strip()] if len(w) > 3 and w.isalpha() and len(tok.encode(" " + w, add_special_tokens=False).ids) == 1)
        fn = os.path.join(top, "protect.txt")
        open(fn, "w", encoding="utf-8").write(word)
        old = os.path.getmtime(j.path("teacher.pt"))
        p = job(protect=fn)
        p.compress(3)
        k2 = set(p.prepare()["keep"].tolist())
        check("a protected word stays", tok.encode(" " + word, add_special_tokens=False).ids[0] in k2, f"({word}), {len(k2 - set(t['keep'].tolist()))} more words than before")
        check("the statistics were reused", os.path.getmtime(p.path("teacher.pt")) == old)
        check("the new word table has it", set(p.load("words.pt")["tables"][0]["ids"].tolist()) == k2)
        # ---------------------------------------------- results
        out = os.path.join(top, "x.tithe")
        p.write(out, tuned=False)
        a = score.run("original", p, ("text", "quiz"), quick=True)
        b = score.run(out, p, ("text", "quiz"), quick=True)
        check("original against itself is stored, the file is compared", "kl" in b["text"]["coding"] and "kl" not in a["text"]["coding"], f"distance {b['text']['coding']['kl']:.3f}, dropped {100 * b['text']['coding']['dropped']:.2f}%")
        p.write(out, tuned=False)
        os.utime(out, (1e9, 1e9))
        check("results of a new file with the old name are not reused", "quiz" not in score.run(out, p, ("text",), quick=True))
        # ---------------------------------------------- a model that does not fit the card
        os.environ["TITHE_CARD_MB"] = "560"
        torch.cuda.empty_cache()
        os.remove(p.path("results/original.quick.json"))
        ref = p.load("results/original.pt")
        r = score.run("original", p, score.PARTS[:3], quick=True)
        new = p.load("results/original.pt")
        same = sum(x == y for t in a["quiz"] for x, y in zip(a["quiz"][t]["pred"], r["quiz"][t]["pred"]))
        n = sum(v["n"] for v in a["quiz"].values())
        check("layer by layer gives the same predictions", (ref["l"] - new["l"]).abs().max() < .05 and same > .98 * n, f"largest difference {(ref['l'] - new['l']).abs().max():.3f}, {same} of {n} quiz answers equal")
        check("writing tests are left out", "maths" not in r)
        shutil.rmtree(p.dir)
        h = job()
        h.compress(3)
        check("people's conversations replace the model's own", len(h.load("talks.pt")) > 500 and h.prepare()["fit"]["kind"].unique().tolist() == [0, 1, 2], f"{len(h.load('talks.pt'))} conversations")
    finally:
        for j in jobs:
            shutil.rmtree(j.dir, ignore_errors=True)
        shutil.rmtree(top, ignore_errors=True)
    print(sum(good), "of", len(good), "checks passed")
