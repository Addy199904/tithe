"""The whole way from a model folder to a running .tithe file, with tiny made-up models of several families.

Random models answer nonsense, but the numbers must fit: the file has to reproduce the coded weights in both modes,
and a nearly lossless setting has to predict like the original.
"""
import os
import shutil
import sys
import tempfile
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
warnings.filterwarnings("ignore")
import tany  # noqa: F401, sets up the library path
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

import families
from tany import steps, words
from tany.run import Runner


def tokenizer(path):
    """A small byte-level word list, trained on a few English and code files."""
    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    text = [x for _, x in words.pile(400, 700)]
    t.train_from_iterator(text, trainers.BpeTrainer(vocab_size=1200, special_tokens=["<pad>", "<s>", "</s>", "<turn>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    t.save(os.path.join(path, "tokenizer.json"))


def one(kind, times):
    d = tempfile.mkdtemp(prefix="tany-")
    j = None
    try:
        families.make(kind, d, vocab_size=1216, max_position_embeddings=2048)
        tokenizer(d)
        j = steps.Job(d, say=lambda *a, **k: None)
        shutil.rmtree(j.dir)
        os.makedirs(j.dir)
        j.amount = .04
        s = j.compress(times)
        j.tune(1, steps=6, every=3)
        out = os.path.join(d, "x.tithe")
        n = j.write(out)
        ids = j.prepare()["test"]["ids"][:2, :256].long().cuda()
        from tany.hf import Model
        with torch.inference_mode():
            M = Model(d)
            ref = M.whole()(input_ids=ids, use_cache=False).logits.float()
            keep = j.prepare()["keep"].cuda()
            z = []
            for mode in ("small", "fast"):
                R = Runner(out, mode)
                z.append(R.m(input_ids=ids, use_cache=False).logits.float()[..., keep])
            a, b, c = ref[..., keep].log_softmax(-1), z[0].log_softmax(-1), z[1].log_softmax(-1)
            kl, two = (a.exp() * (a - c)).sum(-1).mean().item(), (c.exp() * (c - b)).sum(-1).mean().item()
            text = "".join(R.answer([dict(role="user", content="Hello")], 8, seed=0))
        ok = kl < .02 and two < .002
        print(f"{kind:13s} {'ok ' if ok else 'BAD'} {n / 1e3:6.0f} kB, {len(keep)} words kept, expected loss {s['loss']:.4f}, measured {kl:.4f}, small against fast mode {two:.1e}, writes {len(text)} characters", flush=True)
        R.r.mm.close()
        R.r.f.close()
        return ok
    except Exception as x:
        print(f"{kind:13s} FAILED {type(x).__name__}: {str(x)[:400]}", flush=True)
        traceback.print_exc()
        return False
    finally:
        if j:
            shutil.rmtree(j.dir, ignore_errors=True)
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["llama", "qwen2", "qwen3", "gemma3_text", "gemma2", "phi3", "olmo2", "lfm2", "gpt_neox", "qwen3_5_text"]
    r = [one(k, 2.2) for k in which]
    print(sum(r), "of", len(r), "families work from start to finish")
