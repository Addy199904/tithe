"""Words and conversations of a model. No PyTorch in here, so that the engine starts quickly."""
import datetime
import functools
import json
import re

import jinja2
import numpy as np
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


def byte_chars():
    """The printable character that stands for each byte in a GPT-2 style word list."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(rest)}


class Words:
    """Every word piece as bytes. keep: ids that exist in a trimmed model (None = all)."""

    def __init__(self, tok, keep=None):
        self.tok = tok
        j = json.loads(tok.to_str())
        bytelevel = '"ByteLevel"' in json.dumps([j.get("decoder"), j.get("pre_tokenizer")])
        v = tok.get_vocab(with_added_tokens=True)
        self.n = max(v.values()) + 1
        self.special = {i for i, t in tok.get_added_tokens_decoder().items()}
        self.b = [None] * self.n
        tab = byte_chars()
        for w, i in v.items():
            if i in self.special:
                continue
            if bytelevel:
                self.b[i] = bytes(tab[c] for c in w) if all(c in tab for c in w) else w.encode("utf-8")
            else:
                m = re.fullmatch(r"<0x([0-9A-F]{2})>", w)
                self.b[i] = bytes([int(m[1], 16)]) if m else w.replace("▁", " ").encode("utf-8")
        self.byte = [None] * 256
        self.id = {}
        for i, b in enumerate(self.b):
            if b:
                if len(b) == 1 and (self.byte[b[0]] is None or re.fullmatch(r"<0x..>", tok.id_to_token(i) or "")):
                    self.byte[b[0]] = i
                self.id.setdefault(b, i)
        self.can_trim = all(x is not None for x in self.byte)
        self.keep = None if keep is None else set(map(int, keep))
        if self.keep is not None:
            self.kid = {b: i for b, i in self.id.items() if i in self.keep}

    def text(self, i):
        """The piece as text, or None when it is only part of a character."""
        try:
            return None if self.b[i] is None else self.b[i].decode("utf-8")
        except UnicodeDecodeError:
            return None

    @functools.lru_cache(1 << 16)
    def split(self, i):
        """A dropped piece as the fewest kept pieces, down to single bytes."""
        s = self.b[i] if i < self.n else None
        if not s:
            return ()
        best = [(0.0, ())] + [None] * len(s)
        for j in range(1, len(s) + 1):
            best[j] = min(((best[k][0] + 1 + 1e-3 * k, best[k][1] + (self.kid[s[k:j]],)) for k in range(j) if s[k:j] in self.kid), key=lambda z: z[0])
        return best[-1][1]

    def fix(self, ids):
        """Rewrite token numbers so that only kept words are used. The text stays exactly the same."""
        if self.keep is None:
            return list(ids)
        return [x for t in ids for x in ((t,) if t in self.keep else self.split(t))]

    def enc(self, s):
        return self.fix(self.tok.encode(s, add_special_tokens=False).ids)

    def count(self, docs):
        c = np.zeros(self.n, np.int64)
        for i in range(0, len(docs), 500):
            e = self.tok.encode_batch(docs[i:i + 500], add_special_tokens=False)
            np.add.at(c, np.concatenate([np.asarray(x.ids, np.int64) for x in e]), 1)
        return c


# ---------------------------------------------------------------- conversations
class Generation(Extension):
    """{% generation %} only marks the model's own text for training. Here its contents are simply printed."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


@functools.lru_cache(8)
def template(text):
    """A chat template, with the same settings and helpers that transformers gives it."""
    def stop(msg):
        raise jinja2.exceptions.TemplateError(msg)
    e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
    e.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    e.globals.update(raise_exception=stop, strftime_now=lambda f: datetime.datetime.now().strftime(f))
    return e.from_string(text)


def render(text, **kw):
    return template(text).render(**{**dict(tools=None, documents=None, add_generation_prompt=True), **kw})


class Chat:
    """The model's own conversation format, stop words and recommended sampling."""

    def __init__(self, files, tok):
        """files: name -> text of the model's small configuration files."""
        cfg = json.loads(files.get("tokenizer_config.json", "{}"))
        t = files.get("chat_template.jinja") or cfg.get("chat_template")
        if isinstance(t, list):
            t = {x["name"]: x["template"] for x in t}.get("default", t[0]["template"])
        self.template = t or "{% for m in messages %}{{ m.role | capitalize }}: {{ m.content }}\n\n{% endfor %}Assistant:"
        self.known = bool(t)
        name = lambda v: v if isinstance(v, str) else (v or {}).get("content")
        self.vars = {k: name(cfg[k]) for k in ("bos_token", "eos_token", "pad_token", "unk_token") if cfg.get(k)}
        g = json.loads(files.get("generation_config.json", "{}"))
        c = json.loads(files.get("config.json", "{}"))
        e = g.get("eos_token_id", c.get("eos_token_id", c.get("text_config", {}).get("eos_token_id")))
        self.stop = set(e if isinstance(e, list) else [] if e is None else [e])
        if self.vars.get("eos_token"):
            self.stop.add(tok.token_to_id(self.vars["eos_token"]))
        self.stop.discard(None)
        self.sampling = {k: g[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty") if g.get(k)}
        a, b = tok.encode("a").ids, tok.encode("a", add_special_tokens=False).ids
        self.start = a[:len(a) - len(b)] if a[-len(b):] == b else []         # what the tokenizer puts in front of plain text
        self.tok = tok

    def text(self, msgs, **kw):
        """The conversation so far, ready for the model to answer."""
        try:
            return render(self.template, messages=msgs, **self.vars, **kw)
        except Exception:
            if msgs[0]["role"] != "system":
                raise
            m = [dict(msgs[1], content=msgs[0]["content"] + "\n\n" + msgs[1]["content"])] + msgs[2:]      # some models know no system role
            return render(self.template, messages=m, **self.vars, **kw)

    def ids(self, msgs, **kw):
        return self.tok.encode(self.text(msgs, **kw), add_special_tokens=False).ids
