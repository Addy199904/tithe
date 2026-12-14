"""Conversations with the engine. No PyTorch in here."""
import time

import numpy as np
from tokenizers import Tokenizer

from .engine import Engine
from .text import Chat, Words

BITE = 512                     # tokens of a long text between two signs of life


def pick(z, temperature, top_p, top_k, rng):
    """Chooses a word from the scores z. Returns its row."""
    if not temperature:
        return int(z.argmax())
    m = z.max()
    c = np.flatnonzero(z >= m - 16 * temperature)            # everything else is at least 9 million times less likely than the best word
    if len(c) > top_k:
        c = c[np.argpartition(-z[c], top_k - 1)[:top_k]]
    c = c[np.argsort(-z[c], kind="stable")]
    p = np.exp((z[c] - m) / temperature, dtype=np.float64)
    p /= p.sum()
    s = p.cumsum()
    s = (p * (s - p <= top_p)).cumsum()
    return int(c[min(np.searchsorted(s, rng.random() * s[-1], "right"), len(c) - 1)])


class Talk:
    """A .tithe file that the engine can run. mode: "small", "fast", or "auto" for fast if it fits the card."""

    def __init__(self, path, mode="auto", experts=None):
        """experts: MB of graphics memory for the experts of a mixture-of-experts model; the rest stays in main memory. None: all on the card."""
        t = time.time()
        self.e = e = Engine(path, mode, experts=experts)
        self.tok = Tokenizer.from_str(e.small["tokenizer.json"])
        self.W = Words(self.tok, e.ids.tolist() if len(e.ids) < min(e.V, self.tok.get_vocab_size()) else None)
        self.chat, self.mode, self.have = Chat(e.small, self.tok), e.mode, []             # have: the tokens that the engine has read
        self.speed = dict(read=0, read_time=0.0, wrote=0, write_time=0.0)                  # of the last answer
        self.loaded = time.time() - t

    def prompt(self, msgs, **kw):
        return self.W.fix(self.chat.ids(msgs, **kw))

    def answer(self, msgs, max_new=1024, temperature=None, top_p=None, top_k=None, seed=None, **kw):
        """Yields the answer piece by piece, and "" now and then while a long text is being read. What the last conversation has in common with this one is not read again."""
        e, s = self.e, self.chat.sampling
        temperature, top_p, top_k = (x if x is not None else s.get(k, d) for x, k, d in ((temperature, "temperature", .7), (top_p, "top_p", .9), (top_k, "top_k", 40)))
        ids, rng, n, again = self.prompt(msgs, **kw), np.random.default_rng(seed), 0, s.get("repetition_penalty", 1)
        while n < min(len(self.have), len(ids) - 1) and self.have[n] == ids[n]:
            n += 1
        if len(ids) >= e.spec.ctx:
            raise ValueError(f"This conversation has {len(ids):,} word pieces, and the model can read {e.spec.ctx:,}. Start a new one or send less text.")
        t = time.perf_counter()
        for i in range(n, len(ids), BITE):
            self.have = ids[:i]
            if i > n:
                self.progress = (i - n) / (len(ids) - n)
                yield ""
            z = e.feed(ids[i:i + BITE], i)
        self.have, now, used = list(ids), time.perf_counter(), np.unique(e.row[ids[-256:]])
        self.speed = v = dict(read=len(ids) - n, read_time=now - t, wrote=0, write_time=0.0)
        out, shown, text, most = [], "", "", min(max_new, e.spec.ctx - len(ids))
        while len(out) < most:
            if again != 1:
                y = z[used]
                z[used] = np.where(y > 0, y / again, y * again)
            r = pick(z, temperature, top_p, top_k, rng)
            t = int(e.ids[r])
            if t in self.chat.stop:
                break
            out.append(t)
            if len(out) < most:                              # the card starts on the next word while this one is shown
                e.start([t], len(self.have))
                self.have.append(t)
            if again != 1 and r not in used:
                used = np.append(used, r)
            text = self.tok.decode(out)
            if not text.endswith("�"):                  # the rest of a letter is still missing
                yield text[len(shown):]
                shown = text
            if len(out) < most:
                z = e.wait()
            v.update(wrote=len(out), write_time=time.perf_counter() - now)
        if text != shown:
            yield text[len(shown):]

    def close(self):
        self.e.close()
