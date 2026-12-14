"""The model's word list: what each word piece is, which ones a profile keeps, and how to write text without the dropped ones."""
import functools
import json
import os
import random
import re
import unicodedata
import zipfile

import numpy as np
import torch
from tokenizers import Tokenizer

from . import DATA
from .text import Words, byte_chars  # noqa: F401

# punctuation, arrows, maths, boxes, currency and emoji: kept for every profile
SYMBOLS = [(0xA0, 0xBF), (0xD7, 0xD7), (0xF7, 0xF7), (0x2B0, 0x2FF), (0x2000, 0x2BFF), (0xFE0F, 0xFE0F), (0xFFFD, 0xFFFD), (0x1F000, 0x1FAFF), (0x20D0, 0x20FF), (0x300, 0x36F)]
SCRIPTS = {"CJK": "Chinese", "HIRAGANA": "Japanese", "KATAKANA": "Japanese", "HANGUL": "Korean", "FULLWIDTH": "Chinese", "IDEOGRAPHIC": "Chinese", "MODIFIER": "Latin", "LATIN": "Latin"}


def script(w):
    """Writing system of a word, from its first letter. '' = no letters."""
    for ch in w:
        if ch.isalpha() or unicodedata.category(ch)[0] == "M":
            n = unicodedata.name(ch, "OTHER").split(" ")[0].split("-")[0]
            return SCRIPTS.get(n, n.capitalize())
    return ""


# ---------------------------------------------------------------- text to learn from
EN = set("the of and to in is that it for you with on as are be this was have or by from at not can an will which if your but we they all has one more when use a i how what do my".split())
XX = set("de la el que en los las una por con para es un le les des et est der die und das ist nicht ein eine den zu che di il non per sono uma os nao em um com para pas qui dans du van het een niet och att som".split())


def is_code(t):
    return len(re.findall(r"[;{}()=<>\[\]]|\breturn\b|\bdef\b|\bclass\b", t)) / max(1, len(t)) > .03


def is_english(t):
    """Plain test for English or code."""
    a, w = sum(ord(c) < 128 for c in t) / max(1, len(t)), re.findall(r"[a-z]+", t.lower())
    s, f = (sum(x in z for x in w) / max(1, len(w)) for z in (EN, XX))
    return a > .93 and (s > .07 and f < .08 or is_code(t) and f < .12)


def table(name, *cols):
    import pyarrow.parquet as pq
    return pq.read_table(os.path.join(DATA, name), columns=list(cols)).to_pydict()


@functools.lru_cache(4)
def pile(lo, hi):
    """(kind, text) of English documents from a slice of the Pile sample. The first 400 documents are only for testing."""
    d = table("NeelNanda_pile-10k__data_train.parquet", "text", "meta")
    return [(m["pile_set_name"], t) for t, m in zip(d["text"][lo:hi], d["meta"][lo:hi]) if is_english(t[:4000])]


CODE = (".py .c .h .cpp .hpp .cc .hh .cxx .ino .java .js .jsx .ts .tsx .cs .go .rs .swift .kt .m .lua .sql .sh .ps1 .bat .cmake .json .yaml .yml .toml .ini .md .txt .html .css .s .ld .dts .param".split())


def files(it, mb, seed=0):
    """A random sample of text files, up to mb megabytes. Long licence headers are skipped."""
    it, out, n = list(it), [], 0
    random.Random(seed).shuffle(it)
    for f in it:
        t = f()
        t = t[t.find("*/") + 2:] if t.lstrip().startswith("/*") and 0 < t.find("*/") < 3000 else t
        if "\0" not in t[:2000] and len(t) > 80:
            out.append(t[:60000])
            n += len(out[-1])
        if n > mb * 1e6:
            break
    return out


def walk(d, ext=tuple(CODE), skip=("site-packages", "node_modules", ".git", "__pycache__", "generated")):
    for r, ds, fs in os.walk(d):
        ds[:] = [x for x in ds if x not in skip]
        for x in fs:
            p = os.path.join(r, x)
            if x.lower().endswith(tuple(ext)) and os.path.getsize(p) < 2e6:
                yield lambda p=p: open(p, encoding="utf-8", errors="ignore").read()


def corpora(folder=None):
    """Named lists of text: English, conversation, source code, and the user's own files."""
    P = pile(400, 10000)
    talk = ("StackExchange", "HackerNews", "Ubuntu IRC")
    g = {"github": [t for s, t in P if s == "Github"], "stack": [t for s, t in P if s in talk], "pile": [t for s, t in P if s not in talk + ("Github", "EuroParl")]}
    d = table("OpenAssistant_oasst1__data_train.parquet", "text", "lang", "deleted")
    g["oasst"] = [t for t, l, x in zip(d["text"], d["lang"], d["deleted"]) if l == "en" and not x]
    g["foreign"] = [t for t, l, x in zip(d["text"], d["lang"], d["deleted"]) if l != "en" and not x]
    w = "".join(table("Salesforce_wikitext__wikitext-2-raw-v1_train.parquet", "text")["text"])
    g["wiki"] = [w[i:i + 50000] for i in range(0, len(w), 50000)]
    g["python"] = files(walk(os.path.dirname(os.__file__), (".py",)), 14)
    g["cpp"] = files(walk(os.path.join(os.path.dirname(torch.__file__), "include"), (".h", ".hpp", ".cuh", ".inl")), 14)
    jdk = os.path.expanduser("~/.jdks")
    for src in (os.path.join(jdk, x, "lib", "src.zip") for x in (os.listdir(jdk) if os.path.isdir(jdk) else [])):
        if os.path.exists(src):
            z = zipfile.ZipFile(src)
            g["java"] = files([lambda n=n: z.read(n).decode("utf-8", "ignore") for n in z.namelist() if n.endswith(".java") and "/java/" in "/" + n], 14)
            break
    if folder:
        g["own"] = files(walk(folder), 30)
        if not g["own"]:
            raise ValueError(f"I found no text or source files in {folder}.")
    return g


# ---------------------------------------------------------------- choosing
def read_protect(*paths):
    out = []
    for p in paths:
        if p and os.path.exists(p):
            out += [w for l in open(p, encoding="utf-8") if not l.startswith("#") for w in l.split()]
    return out


def language_test(E, good, bad, ids):
    """Probability that a piece belongs to English or code, learned from the model's own word vectors of pieces whose use is clear."""
    a, b = good / good.sum(), bad / max(1, bad.sum())
    r, n = a / (a + b + 1e-30), good + bad
    ok = np.zeros(len(good), bool)
    ok[ids] = True
    ok &= (n >= 6) & ((r > .85) | (r < .12))
    i = np.nonzero(ok)[0]
    np.random.default_rng(0).shuffle(i)
    i = i[:60000]
    y = torch.from_numpy((r[i] > .5).astype(np.float32)).cuda()
    X = E(i)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    X.sub_(mu).div_(sd)                     # in place: the same numbers as (X - mu) / sd, without a second copy (a 7B's 60,000 x 3,584 is 860 MB)
    k = int(len(i) * .85)
    w = torch.zeros(X.shape[1] + 1, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")
    bal = torch.where(y[:k] > 0, .5 / y[:k].mean(), .5 / (1 - y[:k].mean()))

    def loss():
        opt.zero_grad()
        l = (bal * torch.nn.functional.binary_cross_entropy_with_logits(X[:k] @ w[:-1] + w[-1], y[:k], reduction="none")).mean() + 3e-3 * w[:-1].pow(2).sum()
        l.backward()
        return l
    opt.step(loss)
    w = w.detach()
    right = ((X[k:] @ w[:-1] + w[-1] > 0) == (y[k:] > 0)).float().mean().item()
    del X, opt
    torch.cuda.empty_cache()
    p = np.zeros(len(good), np.float32)
    for j in range(0, len(ids), 8192):
        p[ids[j:j + 8192]] = torch.sigmoid((E(ids[j:j + 8192]) - mu) / sd @ w[:-1] + w[-1]).cpu().numpy()
    return p, right


RULES = 2                     # raise this when choose() changes, then existing word lists are chosen again
SIGNS = re.compile(r"[a-z][A-Z]|[A-Za-z][^A-Za-z\s'-]|[^A-Za-z '-][A-Za-z]")             # a capital inside a word, or letters next to code signs: ViewById _lon (lon }else


def choose(W, counts, E, protect=(), lang=None, used=()):
    """English + programming: which pieces stay? counts: use per corpus, E: ids -> word vectors, lang: result of an earlier language test,
    used: more ids that must stay. Returns (kept ids, report, language test)."""
    txt = [W.text(i) for i in range(W.n)]
    own = counts.get("own", np.zeros(W.n))
    c = sum(v for k, v in counts.items() if k != "foreign").astype(np.float64) + 20 * own
    plain = [None if t is None else t.strip(" ") for t in txt]
    must = np.zeros(W.n, bool)
    for w in protect:
        for form in (w, " " + w, w.lower(), " " + w.lower()):
            must[W.tok.encode(form, add_special_tokens=False).ids] = True
    must |= own > 0
    must[np.asarray(used, np.int64)] = True
    sp = np.array([i in W.special for i in range(W.n)])
    byte = np.zeros(W.n, bool)
    byte[[i for i in W.byte if i is not None]] = True
    part = np.array([t is None for t in txt]) & ~sp
    asc = np.array([t is not None and t.isascii() for t in txt])
    one = np.array([t is not None and len(t) <= 1 for t in plain])
    word = np.array([t is not None and any(ch.isalpha() for ch in t) for t in txt])
    s = np.array(["" if t is None else script(t) for t in txt])
    sym = np.array([t is not None and all(ord(ch) < 128 or any(a <= ord(ch) <= b for a, b in SYMBOLS) for ch in t) for t in txt])
    lat = np.nonzero((asc | (s == "Latin")) & word & ~sp)[0]
    p, right = lang or language_test(E, c, counts["foreign"].astype(np.float64), lat)
    A, L = asc & ~sp, ~asc & (s == "Latin")
    code = np.array([t is not None and bool(SIGNS.search(t)) for t in txt])                # rare in the samples, but never foreign
    keep = sp | byte | must | (A & ~word) | (A & one) | (A & code) | (sym & ~asc & (~word | one))
    keep |= A & word & ((c >= 15) | (c >= 4) & (p > .02) | (c >= 2) & (p > .1) | (c >= 1) & (p > .25) | (p > .45))
    keep |= L & (one | (c >= 15) | (c >= 4) & (p > .1))
    keep |= (s == "Greek") & (one | (c >= 3)) & (c >= 1) | (s == "Mathematical") & (c >= 1) | np.isin(s, ("Micro", "Ohm", "Angstrom")) & sym
    more = np.argsort(-(c + p) * ~keep * A, kind="stable")[:-int(keep.sum()) % 32]          # the coder works on 32 rows at a time
    keep[more] = True
    gone = ~keep
    kinds = {}
    for i in np.nonzero(gone)[0]:
        k = "parts of foreign letters" if part[i] else "words of other Latin-alphabet languages" if s[i] == "Latin" else s[i] or "other symbols"
        kinds.setdefault(k, []).append(int(i))
    few = [k for k, v in kinds.items() if len(v) < 150 and k != "other symbols"]
    if len(few) > 1:
        kinds[f"{len(few)} rarer writing systems"] = sum((kinds.pop(k) for k in few), [])
    report = dict(total=W.n, kept=int(keep.sum()), language_test=right, lost_use=float(c[gone].sum() / c.sum()), foreign_lost=float(counts["foreign"][gone].sum() / max(1, counts["foreign"].sum())),
                  protected=int(must.sum()), dropped={k: dict(n=len(v), examples=[txt[i].strip() for i in sorted(v, key=lambda i: -c[i] - counts["foreign"][i])[:400:40] if txt[i]]) for k, v in sorted(kinds.items(), key=lambda z: -len(z[1]))},
                  most_used_dropped=[txt[i] for i in np.argsort(-c * gone)[:24] if txt[i]])
    return np.nonzero(keep)[0], report, (p, right)


def load_tok(folder):
    return Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
