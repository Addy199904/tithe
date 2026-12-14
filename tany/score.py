"""Before and after. The original, the .tithe file and a GGUF of the same model take the same tests in the same program.

Model-written Python is screened and then run in a separate, isolated process. C++ and Java are only compiled, never run.
"""
import ast
import concurrent.futures as cf
import ctypes as C
import gc
import glob
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
import torch

from . import ROOT, card, samples, words
from .hf import Files, Unsupported
from .run import Original, Runner, best_mode
from .steps import crc

PARTS = ("text", "quiz", "maths", "python", "compile", "answers", "speed")
VERSION = 3                 # results of older tests do not count
SPEED = 2                   # the same for speed and memory alone
TOP = 512


# ---------------------------------------------------------------- models
class Gguf:
    """Tensors of a GGUF file, unpacked by llama.cpp's own code (ggml-base.dll)."""
    T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

    def __init__(self, path, llama):
        f = open(path, "rb")
        rd = lambda q: struct.unpack("<" + q, f.read(struct.calcsize("<" + q)))
        s = lambda: f.read(rd("Q")[0]).decode("utf-8", "replace")

        def val(t):
            if t == 8:
                return s()
            if t == 9:
                e, n = rd("IQ")
                return np.frombuffer(f.read(struct.calcsize("<" + self.T[e]) * n), self.T[e]) if e in self.T else [val(e) for _ in range(n)]
            return rd(self.T[t])[0]
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _, nt, nkv = rd("IQQ")
        self.kv, self.t = {}, {}
        for _ in range(nkv):
            k = s()
            self.kv[k] = val(rd("I")[0])
        for _ in range(nt):
            n = s()
            d = rd("Q" * rd("I")[0])
            ty, off = rd("IQ")
            self.t[n] = (tuple(reversed(d)), ty, off)
        al = self.kv.get("general.alignment", 32)
        self.base = -(-f.tell() // al) * al
        self.buf = np.frombuffer(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), np.uint8)
        os.add_dll_directory(llama)
        g = self.g = C.CDLL(os.path.join(llama, "ggml-base.dll"))
        g.ggml_type_name.restype, g.ggml_row_size.restype, g.ggml_row_size.argtypes = C.c_char_p, C.c_size_t, [C.c_int, C.c_int64]
        for ty in {v[1] for v in self.t.values()}:
            g.ggml_quantize_init(C.c_int(ty))

    def get(self, n, part=None):
        """A tensor as ordinary numbers. part: only this slice of the first dimension (llama.cpp keeps the experts of a layer in one tensor)."""
        sh, ty, off = self.t[n]
        if part is not None:
            off, sh = off + part * self.g.ggml_row_size(ty, sh[-1]) * int(np.prod(sh[1:-1])), sh[1:]
        m, w = int(np.prod(sh[:-1])), sh[-1]
        rb = self.g.ggml_row_size(ty, w)
        raw = np.ascontiguousarray(self.buf[self.base + off:self.base + off + rb * m])
        if ty in (0, 1, 30):
            x = torch.from_numpy(raw.copy().view({0: np.float32, 1: np.float16, 30: np.int16}[ty]))
            return (x.view(torch.bfloat16) if ty == 30 else x).float().view(sh)
        out = np.empty(sh, np.float32)
        fn = getattr(self.g, "dequantize_row_" + self.g.ggml_type_name(C.c_int(ty)).decode())
        fn.argtypes, fn.restype = [C.c_void_p, C.c_void_p, C.c_int64], None
        fn(raw.ctypes.data, out.ctypes.data, m * w)
        return torch.from_numpy(out)


MAP = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
       "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm"}


class Borrowed:
    """One tensor of a GGUF under its name in the original model. Read and unpacked only when asked for, like hf.Stored."""

    def __init__(self, G, n, part, shape):
        self.G, self.n, self.part, self.shape = G, n, part, shape
        if [*(G.t[n][0] if part is None else G.t[n][0][1:])] != [*shape]:
            raise ValueError(f"{n} has another shape in the GGUF")

    def __getitem__(self, i):
        return self.G.get(self.n, self.part).to(torch.bfloat16)[i]


def borrowed(G, k, shape):
    """Tensor k of an original model, taken from the GGUF."""
    a = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.(weight|bias)", k)
    if not a:
        return Borrowed(G, {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}[k], None, shape)
    e = re.fullmatch(r"mlp\.experts\.(\d+)\.(gate|up|down)_proj", a[2])
    n = f"ffn_{e[2]}_exps" if e else "ffn_gate_inp" if a[2] == "mlp.gate" else {v: n for n, v in MAP.items()}[a[2]]
    return Borrowed(G, f"blk.{a[1]}.{n}.{a[3]}", int(e[1]) if e else None, shape)


class FromGguf(Original):
    """The original's frame filled with the weights of a GGUF."""

    def __init__(self, folder, gguf, llama):
        super().__init__(folder)
        M = self.M
        if M.cfg.model_type == "olmoe" or M.cfg.model_type in ("qwen2", "qwen3") and self.bits != 16:      # read layer by layer, like its original (OLMoE; a 7B Qwen)
            G, self.m = Gguf(gguf, llama), None
            M.files.where = {k: borrowed(G, k, x.shape) for k, x in M.files.where.items()}
            M.tables_to("cpu")                         # the original's word tables leave the card first: a 7B's two take 2.2 GB
            M.load(-1)
            M.tables_to(M.device)
            return
        if M.cfg.model_type not in ("qwen2", "qwen3") or self.bits != 16:
            raise Unsupported("GGUF files can only be compared for OLMoE, and for Qwen models that fit the card in 16 bits.")
        G, p = Gguf(gguf, llama), dict(self.m.named_parameters())
        for n in G.t:
            a = n.split(".")
            k = f"{M.lname}.{a[1]}.{MAP[a[2]]}.{a[3]}" if a[0] == "blk" else {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight", "output.weight": "lm_head.weight"}[n]
            if n != "output.weight" or not M.tied:
                p[k].data.copy_(G.get(n).view(p[k].shape))


class Engined:
    """A mixture-of-experts .tithe file that writes its test answers with the engine, one question at a time, always the most likely word.
    PyTorch would go through all experts of every layer one by one, ten times slower."""

    def __init__(self, path):
        from .talk import Talk
        self.t = Talk(path)
        self.m, self.cfg, self.chat, self.W, self.tok = self.t, None, self.t.chat, self.t.W, self.t.tok

    def many(self, prompts, max_new=384, say=None, temperature=0, **kw):
        e, out, t0, tk = self.t.e, {}, time.time(), 0
        for i, p in enumerate(prompts):
            z, o = e.feed(p, 0), []
            while len(o) < max_new:
                o.append(int(e.ids[int(z.argmax())]))
                if o[-1] in self.chat.stop or len(o) == max_new:
                    break
                z = e.feed(o[-1:], len(p) + len(o) - 1)
            out[i], tk = list(p) + o, tk + len(o)
            if say and (i + 1) % 16 == 0:
                el = time.time() - t0
                say(f"{i + 1} of {len(prompts)} answers, {tk / el:.0f} tokens/s, about {el / (i + 1) * (len(prompts) - i - 1) / 60:.0f} min left")
        yield out


class Served:
    """A GGUF that writes its test answers in llama.cpp itself, from the same token numbers, always the most likely word."""

    def __init__(self, gguf, like, llama, port=8093):
        self.m, self.cfg, self.chat, self.W, self.tok, self.port = self, None, like.chat, like.W, like.tok, port
        self.p = subprocess.Popen([os.path.join(llama, "llama-server.exe"), "-m", gguf, "-c", "4096", "-np", "1", "-fitt", "400", "--host", "127.0.0.1", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(300):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200:
                    return
            except OSError:
                pass
            if self.p.poll() is not None:
                break
            time.sleep(1)
        self.close()
        raise Unsupported("llama.cpp could not open " + gguf)

    def close(self):
        self.p.terminate()
        self.p.wait()

    def ask(self, ids, n):
        q = dict(prompt=[int(x) for x in ids], n_predict=n, temperature=0, top_k=1, repeat_penalty=1, cache_prompt=False, return_tokens=True)
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", json.dumps(q).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=1800))

    def many(self, prompts, max_new=384, say=None, temperature=0, **kw):
        out, t0, tk = {}, time.time(), 0
        for i, p in enumerate(prompts):
            r = self.ask(p, max_new)
            o = r["tokens"]
            j = next((j for j, t in enumerate(o) if t in self.chat.stop), None)
            o = o[:j + 1] if j is not None else o + [min(self.chat.stop)] * (r["stop_type"] == "eos")
            out[i], tk = list(p) + o, tk + len(o)
            if say and (i + 1) % 16 == 0:
                el = time.time() - t0
                say(f"{i + 1} of {len(prompts)} answers, {tk / el:.0f} tokens/s, about {el / (i + 1) * (len(prompts) - i - 1) / 60:.0f} min left")
        yield out


EXL3_ENV = os.path.join(ROOT, "work", "exl3-env", "Lib", "site-packages")


def exl3_files(path):
    """What an EXL3 folder needs to run: weights, config and tokenizer (the .tithe file holds the same small files)."""
    return sorted(f for f in glob.glob(os.path.join(path, "*")) if f.endswith((".safetensors", ".json")) and os.path.basename(f) != "vocab.json")     # vocab.json repeats tokenizer.json


class Exl3:
    """An EXL3 folder (ExLlamaV3, installed apart in work\\exl3-env). Next-word scores come from its own forward pass,
    one text at a time; answers are written by its generator from the same token numbers, always the most likely word."""

    def __init__(self, path, folder):
        if EXL3_ENV not in sys.path:
            sys.path.append(EXL3_ENV)                # after our own packages, so the tokenizer stays the same
        os.environ.setdefault("CC", os.path.join(EXL3_ENV, "triton", "runtime", "tcc", "tcc.exe"))      # triton looks for it beside the running Python
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer
        from exllamav3.generator.sampler import ArgmaxSampler
        self.x = Model.from_config(Config.from_directory(path))
        cache = Cache(self.x, max_num_tokens=16384)              # for writing; it has to exist before the model is loaded
        self.x.load()
        self.gen, self.Argmax = (cache, Generator, Tokenizer, self.x.config), ArgmaxSampler
        self.tok, small = words.load_tok(folder), samples.small_files(folder)
        self.chat, self.W, self.cfg, self.m = samples.Chat(small, self.tok), words.Words(self.tok), None, self

    def close(self):
        self.x.unload()

    def get_decoder(self):
        return self.forward

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        """(scores of all words [B, P, V] in float,), like a transformers decoder: every position for a single text, only the last one for a padded batch."""
        if attention_mask is None:
            return torch.cat([self.x.forward(r[None], {"attn_mode": "flash_attn_nc"}).float() for r in input_ids]),
        return torch.cat([self.x.forward(r[m.bool()][None], {"attn_mode": "flash_attn_nc", "last_tokens_only": 1}).float()
                          for r, m in zip(input_ids, attention_mask)]),

    def many(self, prompts, max_new=384, say=None, temperature=0, **kw):
        from exllamav3 import Job
        cache, Generator, Tokenizer, cfg = self.gen
        if not hasattr(self, "g"):
            self.g = Generator(self.x, cache, Tokenizer.from_config(cfg))
        out, got, t0, tk = {}, {}, time.time(), 0
        for i, p in enumerate(prompts):
            self.g.enqueue(Job(torch.tensor([p]), max_new_tokens=max_new, sampler=self.Argmax(), stop_conditions=sorted(self.chat.stop), identifier=i))
            got[i] = []
        while self.g.num_remaining_jobs():
            for r in self.g.iterate():
                i = r["identifier"]
                if "token_ids" in r:
                    got[i] += r["token_ids"].flatten().tolist()
                if r.get("eos"):
                    o = got[i] + ([r["eos_triggering_token_id"]] if r.get("eos_reason") == "stop_token" else [])
                    out[i], tk = list(prompts[i]) + o, tk + len(o)
                    if say and len(out) % 16 == 0:
                        el = time.time() - t0
                        say(f"{len(out)} of {len(prompts)} answers, {tk / el:.0f} tokens/s, about {el / len(out) * (len(prompts) - len(out)) / 60:.0f} min left")
        yield out


def moe(src):
    from .codec.container import Reader
    return src.endswith(".tithe") and bool(Reader(src).meta.get("moe"))


def open_model(src, folder, llama=None, exact=False):
    if src == "original":
        return Original(folder, exact)
    if src.endswith(".gguf"):
        return FromGguf(folder, src, llama)
    if src.endswith(".exl3"):
        return Exl3(src, folder)
    return Runner(src, best_mode(src))            # both modes give the same answers


# ---------------------------------------------------------------- speed
def speed(src, folder, llama, ram=None):
    """Speed and graphics memory in a program of its own, the way the file would normally be used: writing 256 tokens, reading 1024. GGUF files run in llama.cpp.
    ram: MB of graphics memory for experts, for a second measurement with the other experts in main memory."""
    gc.collect()
    torch.cuda.empty_cache()

    def chat(*mode):
        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "stats.json")
            r = subprocess.run([sys.executable, "-X", "utf8", "-m", "tany", "chat", folder if src == "original" else src, "--ask", ASKS[0], "--max", "256", "--stats", fn, *mode], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
            return json.load(open(fn)) if os.path.exists(fn) else dict(note=(r.stderr.strip().splitlines() or ["failed"])[-1])
    if not src.endswith(".gguf"):
        v = chat()
        v = dict(v, small=chat("--small"), by=SPEED) if v.get("mode") == "fast" and "reading" in v else dict(v, by=SPEED)
        if ram and src != "original":
            v["ram"] = dict(chat("--expert-memory", str(ram)), mb=ram)
            if v["ram"].get("mode") == "fast":
                v["ram"]["small"] = chat("--small", "--expert-memory", str(ram))
        return v
    out, most = dict(by=SPEED), 0
    for k, p, n in (("tokens", 0, 256), ("reading", 1024, 0)):
        before = card.smi("memory.used") or 0
        x = subprocess.Popen([os.path.join(llama, "llama-bench.exe"), "-m", src, "-ngl", "99", "-p", str(p), "-n", str(n), "-r", "2", "-o", "json"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        while x.poll() is None:
            most = max(most, (card.smi("memory.used") or 0) - before) if n else most
            time.sleep(.2)
        out[k] = json.loads(x.stdout.read())[0]["avg_ts"]
    return dict(out, memory=most)


# ---------------------------------------------------------------- tests
def padded(R, prompts):
    """Left-padded batch: token numbers, mask, positions."""
    P = -(-max(map(len, prompts)) // 32) * 32
    ids, see = torch.zeros(len(prompts), P, dtype=torch.long, device="cuda"), torch.zeros(len(prompts), P, dtype=torch.long, device="cuda")
    for i, p in enumerate(prompts):
        ids[i, P - len(p):], see[i, P - len(p):] = torch.tensor(p, device="cuda"), 1
    return dict(input_ids=ids, attention_mask=see, position_ids=(see.cumsum(1) - 1).clamp(min=0))


def states(R, batches):
    """Hidden states of every batch after the last layer, one batch after the other. A model that does not fit the card is read layer by layer."""
    if R.m is not None:
        for b in batches:
            yield R.m.get_decoder()(**b, use_cache=False)[0]
        return
    M, i = R.M, 0
    while i < len(batches):
        room, h, calls = .4 * card.ram_free(), [], []             # what fits into RAM goes through the layers together
        while i < len(batches) and (not h or room > 0):
            x, c = M.start(**{"ids" if k == "input_ids" else k: v for k, v in batches[i].items()})
            h.append(x.cpu())
            calls.append(c)
            room -= 2 * x.numel()
            i += 1
        for l in range(M.NL):
            M.load(l)
            for k, c in enumerate(calls):
                h[k] = M.layer(l, h[k].cuda(), c[l]).cpu()
            M.drop(l)
        yield from (x.cuda() for x in h)


def scores(R, h):
    """[N, D] from states() -> scores of all words [N, V]."""
    if R.m is None:
        return R.M.finish(h)
    if isinstance(R, Exl3):
        return h.float()                # its forward pass already gave the scores
    c = R.cfg.get_text_config()
    z = R.m.get_output_embeddings()(h[None].to(torch.bfloat16))[0].float() / getattr(c, "logits_scaling", 1)
    k = getattr(c, "final_logit_softcapping", None)
    return z if not k else torch.tanh(z / k) * k


@torch.inference_mode()
def text(R, test, ref, save):
    """How far are the next-word predictions from the original's? A model without some of the words is compared on the words it has; the share
    of the original's prediction that goes to the missing ones is reported as "dropped". ref: the original's own result, or None to make it."""
    out, keep, have = {}, [], None
    if R.W.keep is not None:
        have = torch.zeros(R.cfg.get_text_config().vocab_size, dtype=torch.bool, device="cuda")
        have[torch.tensor(sorted(R.W.keep), device="cuda")] = True
    X, at, step = test["ids"].long().cuda(), 0, 256
    for r, h in enumerate(states(R, [dict(input_ids=x[None]) for x in X])):
        pos = torch.nonzero(test["mask"][r][:-1])[:, 0].cuda()               # the word after the last one is unknown
        o = out.setdefault(samples.KINDS[int(test["kind"][r])], dict(n=0, loss=0.0, kl=0.0, same=0, dropped=0.0))
        s = 0
        while s < len(pos):
            i = pos[s:s + step]
            try:
                z = scores(R, h[0, i]).log_softmax(-1)
            except torch.OutOfMemoryError:          # a 7B's 152k-word scores beside its layers on a 4 GB card: fewer positions at once (every position is scored on its own, so the numbers stay the same)
                z = None
                torch.cuda.empty_cache()
                if step <= 16:
                    raise
                step //= 2
                continue
            s += len(i)
            o["n"] += len(i)
            o["loss"] -= z.gather(1, X[r, i + 1, None]).clamp(min=-30).sum().item()
            if ref is None:
                v, j = z.topk(min(TOP, z.shape[1]))
                keep.append((j.int().cpu(), v.half().cpu()))
                continue
            j, p = ref["i"][at:at + len(i)].cuda().long(), ref["l"][at:at + len(i)].cuda().float().exp()
            at += len(i)
            if have is not None:
                gone = (p * ~have[j]).sum(1, keepdim=True)
                p = p * have[j] / (1 - gone).clamp(min=.01)
                o["dropped"] += gone.sum().item()
            q = z.gather(1, j)
            a, b = (1 - p.sum(1)).clamp(min=1e-6), (1 - q.exp().sum(1)).clamp(min=1e-6)
            o["kl"] += ((p * (p.clamp(min=1e-30).log() - q.clamp(min=-30))).sum(1) + a * (a / b).log()).sum().item()
            o["same"] += (z.argmax(1) == j.gather(1, p.argmax(1, keepdim=True))[:, 0]).sum().item()
    if ref is None:
        save(dict(i=torch.cat([a for a, _ in keep]), l=torch.cat([b for _, b in keep])))
    return {k: dict(n=o["n"], loss=o["loss"] / o["n"], **({} if ref is None else {x: o[x] / o["n"] for x in ("kl", "same", "dropped")})) for k, o in out.items()}


LET = "ABCDE"


def quizzes(name, n):
    if name.startswith("ARC"):
        d = words.table(f"allenai_ai2_arc__{name}_test.parquet", "question", "choices", "answerKey")
        it = [(q, c["text"], c["label"].index(a)) for q, c, a in zip(d["question"], d["choices"], d["answerKey"]) if len(c["text"]) <= 5]
    elif name == "MMLU":
        d = words.table("cais_mmlu__all_test.parquet", "question", "choices", "answer")
        it = [x for x in zip(d["question"], d["choices"], d["answer"]) if len(x[0]) < 1500]
    else:
        d = words.table("Rowan_hellaswag__data_validation.parquet", "ctx", "endings", "label")
        it = [("Which option best continues this text?\n" + c, e, int(l)) for c, e, l in zip(d["ctx"], d["endings"], d["label"])]
    return [it[i] for i in np.random.default_rng(0).permutation(len(it))[:n]]


@torch.inference_mode()
def quiz(R, items):
    """Multiple choice: which answer letter does the model find most likely?"""
    ask = lambda q, ch: q.strip() + "\n" + "\n".join(f"{LET[i]}. {c}" for i, c in enumerate(ch)) + "\nAnswer with the letter of the correct option only."
    e = [R.W.fix(R.chat.ids([dict(role="user", content=ask(q, c))])) for q, c, _ in items]
    lid = torch.tensor([R.tok.encode(x, add_special_tokens=False).ids[0] for x in LET], device="cuda")
    order, pred, i = sorted(range(len(e)), key=lambda i: len(e[i])), np.zeros(len(e), int), 0
    parts = []
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * (len(e[order[j]]) + 31) <= 3072:
            j += 1
        parts.append(order[i:j])
        i = j
    for part, h in zip(parts, states(R, [padded(R, [e[k] for k in p]) for p in parts])):
        z = scores(R, h[:, -1])[:, lid]
        for a, k in enumerate(part):
            pred[k] = int(z[a, :len(items[k][1])].argmax())
    return pred


def write(R, asks, new, say, most=1536):
    """Answers to plain questions, always the most likely word. Those not finished after `new` tokens are written again with room for `most`.
    A model that does not fit the card writes layer by layer, and stops after `new` tokens."""
    w, out = R if isinstance(R, (Engined, Served, Exl3)) else samples.Writer(R.m, R.cfg, R.chat) if R.m is not None else samples.Layered(R.M, R.cfg, R.chat), {}
    ps = [R.W.fix(R.chat.ids([dict(role="user", content=a)])) for a in asks]
    for out in w.many(ps, new, say=say, temperature=0):
        pass
    late, more = [i for i in range(len(ps)) if out[i][-1] not in R.chat.stop and R.m is not None], {}
    for more in w.many([ps[i] for i in late], most, say=say, temperature=0) if late else ():
        pass
    out.update({i: more[k] for k, i in enumerate(late)})
    return [R.tok.decode(out[i][len(p):]) for i, p in enumerate(ps)]


def number(s):
    """The result of a maths reply: the number in its last \\boxed{}, or else its last number."""
    for x in [*re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", s.replace("{,}", ","))[::-1], s]:
        n = re.findall(r"-?\d[\d,]*\.?\d*", x)
        if n:
            return float(n[-1].replace(",", "").rstrip("."))
    return None


# ---------------------------------------------------------------- Python problems
MODS = set("typing math cmath re collections itertools functools string hashlib heapq bisect operator statistics copy random datetime decimal fractions numbers array enum dataclasses abc time".split())
BAD = set("open exec eval compile __import__ input globals locals vars setattr delattr getattr breakpoint exit quit memoryview __builtins__ __loader__ __spec__ help".split())
ASK = "Complete this Python function. Reply with the whole function, including any imports it needs, in one code block.\n\n```python\n{}\n```"


def problems():
    d = words.table("openai_openai_humaneval__openai_humaneval_test.parquet", "prompt", "entry_point", "test")
    return [p for p in (dict(zip(d, x)) for x in zip(*d.values())) if p["entry_point"] != "do_algebra"]          # its official answer needs eval(), which is not allowed here


def unsafe(code):
    """Only harmless building blocks: listed imports, no files, processes, dynamic code or dunder tricks."""
    try:
        t = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return "syntax"
    for n in ast.walk(t):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in MODS for a in n.names):
            return "import"
        if isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").split(".")[0] not in MODS):
            return "import"
        if isinstance(n, ast.Name) and n.id in BAD:
            return "name " + n.id
        if isinstance(n, ast.Attribute) and (n.attr.startswith("__") or n.attr in ("system", "popen", "modules", "builtins", "os", "sys", "subprocess")):
            return "attribute " + n.attr
    return None


def run_python(a):
    p, reply = a
    b = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", reply, re.S | re.I)
    f = f"def {p['entry_point']}"
    code = next((x for x in b if f in x), b[0] if b else reply)
    code = code if f in code else p["prompt"] + code
    head = p["prompt"][:p["prompt"].rindex(f)] if p["prompt"].count("\ndef ") > 1 else p["prompt"][:p["prompt"].index("def ")]
    code = head + "\n" + code
    bad = unsafe(code) or unsafe(p["test"])
    if bad:
        return False, bad
    with tempfile.TemporaryDirectory() as d:
        fn = os.path.join(d, "t.py")
        open(fn, "w", encoding="utf-8").write(f"{code}\n\n{p['test']}\n\ncheck({p['entry_point']})\nprint('PASSED-ALL')\n")
        try:
            r = subprocess.run([sys.executable, "-I", "-S", "-B", fn], cwd=d, capture_output=True, text=True, timeout=12, stdin=subprocess.DEVNULL, env={"SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:/Windows")})
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return r.stdout.strip().endswith("PASSED-ALL"), (r.stderr.strip().splitlines() or ["ok"])[-1][:90]


# ---------------------------------------------------------------- compilers
TASKS = """checks whether a 9x9 Sudoku board is valid|prints the calendar of a given month|converts an integer to Roman numerals|prints a matrix in spiral order|computes the Levenshtein distance of two strings|evaluates an expression in reverse Polish notation|checks whether a date in the form YYYY-MM-DD is valid|simulates Conway's Game of Life for ten steps|computes an integer square root by binary search|merges overlapping intervals|computes the determinant of a square matrix|adds and multiplies polynomials with a Polynomial class|adds two very large integers given as strings|prints a histogram of word lengths in a text|simulates round-robin process scheduling|manages a small shop inventory with add, remove and search|keeps a grade book and prints class averages|models a parking lot with cars and trucks|simulates a vending machine as a state machine|encodes and decodes Morse code|encrypts and decrypts text with the Vigenere cipher|prints Pascal's triangle|finds all perfect numbers below 10000|finds the longest increasing subsequence|solves the coin change problem|finds the maximum subarray sum|computes how much rain water is trapped between bars|computes the product of all other elements without division|merges k sorted lists|finds the k-th smallest value in a binary search tree|serializes and deserializes a binary tree|solves the word break problem|finds a minimum spanning tree with Kruskal's algorithm|finds all-pairs shortest paths with Floyd-Warshall|finds a path on a grid with A*|finds the fewest knight moves between two squares|counts islands in a grid of land and water|solves matrix chain multiplication|rotates a square image by 90 degrees in place|simulates an elevator serving requests|implements a matrix class with operator-like add and multiply methods|implements a generic priority queue without using the library one|implements an event scheduler ordered by time|filters sensor samples with a median filter|converts between RGB and HSV colours|simulates a drone altitude controller with a PID loop|finds strongly connected components of a graph|implements a text-based hangman game|computes a weighted average and standard deviation of measurements|implements an undo and redo history for a text editor""".split("|")
PROG = {"C++": "Write a complete C++17 program that {}. Use only the standard library. Include main with a short demonstration. Keep it short: at most 50 lines, no comments. Reply with one code block only.",
        "Java": "Write a complete Java 17 program that {}. Use only the standard library. Put everything in one file with a main method that gives a short demonstration. Keep it short: at most 50 lines, no comments. Reply with one code block only."}


def compilers():
    """(MSVC compiler, its include folders, javac), None for what is not installed."""
    vc = sorted(glob.glob("C:/Program Files*/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*"))
    sdk = sorted(glob.glob("C:/Program Files (x86)/Windows Kits/10/Include/*/ucrt"))
    jc = sorted(glob.glob(os.path.expanduser("~/.jdks/*/bin/javac.exe")) + glob.glob("C:/Program Files/Java/*/bin/javac.exe"))
    cl = (vc[-1] + "/bin/Hostx64/x64/cl.exe", ";".join([vc[-1] + "/include", sdk[-1], sdk[-1][:-4] + "shared", sdk[-1][:-4] + "um"])) if vc and sdk else (None, None)
    return (*cl, jc[-1] if jc else None)


def compile_one(a):
    lang, reply, (cl, inc, javac) = a
    b = re.findall(r"```[^\n]*\n(.*?)(?:```|\Z)", reply, re.S)
    s, env = max(b, key=len) if b else reply, {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:/Windows")}
    with tempfile.TemporaryDirectory() as d:
        env.update(TEMP=d, TMP=d)
        if lang == "C++":
            f, cmd = "a.cpp", [cl, "/nologo", "/Zs", "/std:c++20", "/EHsc", "/utf-8", "/w", "a.cpp"]
            env["INCLUDE"] = inc
        else:
            m = re.search(r"public\s+(?:final\s+|abstract\s+)*(?:class|interface|enum|record)\s+(\w+)", s)
            f = (m.group(1) if m else "Main") + ".java"
            cmd = [javac, "-proc:none", "-nowarn", "-encoding", "utf-8", "-d", d + "/out", f]
        open(os.path.join(d, f), "w", encoding="utf-8").write(s)
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, errors="replace", timeout=90, env=env)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    e = [x for x in (r.stdout + r.stderr).splitlines() if "error" in x]
    return r.returncode == 0, (e or ["ok"])[0][-110:]


# ---------------------------------------------------------------- answers to read
ASKS = ["Write a C++ function for Arduino that reads a 10k NTC thermistor on pin A0 and returns the temperature in degrees Celsius.",
        "What does a watchdog timer do, and where in my firmware should I feed it?",
        "Write a Python function that takes an NMEA GGA sentence and returns latitude and longitude in decimal degrees.",
        "Write a Java method that returns the longest common prefix of an array of strings.",
        "What is priority inversion in an RTOS, and how is it avoided?",
        """This C function sometimes returns garbage. Why, and how do I fix it?

```c
char *sensor_name(int id) {
    char buf[16];
    snprintf(buf, sizeof buf, "sensor%d", id);
    return buf;
}
```""",
        "Write a short, friendly email asking a supplier for the datasheet of a motor driver.",
        "A train leaves at 14:35 and arrives at 17:10. How long does the trip take?"]


QUESTIONS = os.path.join(ROOT, "profiles", "questions.txt")


def questions(path=QUESTIONS):
    """The question list: blocks separated by lines with only ---; blocks of # lines are notes. The built-in questions if there is no file."""
    if not os.path.exists(path):
        return list(ASKS)
    blocks = re.split(r"(?m)^---[ \t]*$", open(path, encoding="utf-8").read().replace("\r\n", "\n"))
    out = [b.strip() for b in blocks if b.strip() and not all(x.startswith("#") for x in b.strip().splitlines())]
    if not out:
        raise ValueError(f"{path} has no questions.")
    return out


def answers(path):
    """{question: answer} stored for one model. Older files hold only the answers to the built-in questions."""
    a = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    return {x["question"]: x["answer"] for x in a} if a and isinstance(a[0], dict) else dict(zip(ASKS, a))


# ---------------------------------------------------------------- everything
def run(src, job, parts=PARTS, llama=None, quick=False, slow=False, ram=None):
    """All tests for one model. Finished parts are kept in the results folder of the job. slow: an original that does not fit the card
    also takes the long writing tests, layer by layer."""
    name = "original" if src == "original" else os.path.basename(src)
    src = src if src == "original" else os.path.abspath(src)
    d = job.path("results")
    os.makedirs(d, exist_ok=True)
    fn, t = os.path.join(d, name + (".quick" if quick else "") + ".json"), job.prepare()["test"]
    st = [os.stat(f) for f in (Files(job.model).paths if src == "original" else exl3_files(src) if src.endswith(".exl3") else [src])]
    who = [VERSION, sum(s.st_size for s in st), int(max(s.st_mtime for s in st)), bool(quick), crc(t["ids"])]           # stored results only count for the same file and questions
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    out = out if out.get("who") == who else dict(who=who)
    asks = questions()
    todo = [p for p in parts if p not in out or p == "speed" and (out[p].get("by") != SPEED or ram and src != "original" and out[p].get("ram", {}).get("mb") != ram) or p == "answers" and out[p].get("key") != crc("\n---\n".join(asks))]
    if not todo:
        return out

    def put(k, v):
        out[k] = v
        json.dump(out, open(fn, "w"), indent=1)
        brief = {a: round(b, 1) if isinstance(b, float) else b if not isinstance(b, dict) else {x: round(y, 4) if isinstance(y, float) else y for x, y in b.items() if x != "pred"} for a, b in v.items()}
        job.say(f"{name} {k}: {brief}")
    if "speed" in todo:
        put("speed", speed(src, job.model, llama, ram))
    if todo == ["speed"]:
        return out
    card.limit()
    exact = "text" in todo or "quiz" in todo
    R, t0 = open_model(src, job.model, llama, exact), time.time()
    if R.m is None:
        job.say("the original does not fit this card, so it takes the first tests layer by layer")
    if "text" in todo:
        ref = None if src == "original" else job.load("results/original.pt") if job.have("results/original.pt") else {}
        if ref is not None and ref.get("texts") != who[-1]:
            raise ValueError("Test the original first, the others are compared with it.")
        put("text", text(R, t, ref, lambda x: job.save(dict(x, texts=who[-1]), "results/original.pt")))
    if "quiz" in todo:
        o = {}
        for t, n in (("ARC-Easy", 600), ("ARC-Challenge", 1000), ("MMLU", 1400), ("HellaSwag", 600)):
            it = quizzes(t, n // 5 if quick else n)
            p = quiz(R, it)
            o[t] = dict(right=int(sum(a == b[2] for a, b in zip(p, it))), n=len(it), pred=p.tolist())
        put("quiz", o)
    if R.m is None and src.endswith(".gguf") and set(todo) & {"maths", "python", "compile", "answers"}:
        gc.collect()
        torch.cuda.empty_cache()
        R, out["writer"] = Served(src, R, llama), "llama.cpp"
        job.say("llama.cpp writes the answers, one question at a time")
    elif R.m is None and exact and set(todo) - {"text", "quiz", "speed"}:
        R = None                # the first copy keeps the word tables on the card (a 7B's: 2.2 GB): free it before opening again
        gc.collect()
        torch.cuda.empty_cache()
        R = open_model(src, job.model)
    if moe(src) and set(todo) & {"maths", "python", "compile", "answers"}:
        R = None
        gc.collect()
        torch.cuda.empty_cache()
        R = Engined(src)
        out["writer"] = "engine"
        job.say(f"mixture of experts: the engine writes the answers ({R.t.mode} mode), one question at a time")
    if R.m is None:
        long = [p for p in ("maths", "python", "compile") if p in todo]
        if long and not slow:
            job.say(f"the original does not fit this card, so it writes layer by layer, which takes hours for {', '.join(long)}: left out (--slow runs them)")
            todo = [p for p in todo if p not in long]
        elif todo:
            job.say("the original does not fit this card, so it writes layer by layer: every word reads the whole model once for all questions together")
    if "maths" in todo:
        q = words.table("openai_gsm8k__main_test.parquet", "question", "answer")
        ix = np.random.default_rng(0).permutation(len(q["question"]))[:48 if quick else 192]
        a = write(R, [q["question"][i].strip() + "\nThink step by step, then finish with 'Answer: <number>'." for i in ix], 448, job.say)
        ok = [number(x) == number(q["answer"][i]) for x, i in zip(a, ix)]
        json.dump([dict(question=q["question"][i], right=q["answer"][i], reply=x, ok=b) for x, i, b in zip(a, ix, ok)], open(fn[:-5] + ".maths.json", "w"), indent=1)
        put("maths", dict(GSM8K=dict(right=sum(ok), n=len(ix))))
    if "python" in todo:
        ps = problems()[::4 if quick else 1]
        a = write(R, [ASK.format(p["prompt"].rstrip()) for p in ps], 512, job.say)
        with cf.ThreadPoolExecutor(5) as ex:
            r = list(ex.map(run_python, zip(ps, a)))
        json.dump([dict(task=p["entry_point"], reply=x, ok=b, why=w) for p, x, (b, w) in zip(ps, a, r)], open(fn[:-5] + ".python.json", "w"), indent=1)
        put("python", dict(HumanEval=dict(right=sum(b for b, _ in r), n=len(r))))
    if "compile" in todo:
        c = compilers()
        ps = [(l, t) for l in PROG for t in TASKS[::5 if quick else 1] if c[0 if l == "C++" else 2]]
        a = write(R, [PROG[l].format(t) for l, t in ps], 896, job.say)
        with cf.ThreadPoolExecutor(5) as ex:
            r = list(ex.map(compile_one, [(l, x, c) for (l, _), x in zip(ps, a)]))
        json.dump([dict(lang=l, task=t, reply=x, ok=b, why=w) for (l, t), x, (b, w) in zip(ps, a, r)], open(fn[:-5] + ".compile.json", "w"), indent=1)
        put("compile", {l: dict(right=sum(b for (k, _), (b, _) in zip(ps, r) if k == l), n=sum(k == l for k, _ in ps)) for l in PROG})
    if "answers" in todo:
        a = write(R, asks, 640, None)
        json.dump([dict(question=q, answer=x) for q, x in zip(asks, a)], open(os.path.join(d, name + ".answers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        put("answers", dict(n=len(a), key=crc("\n---\n".join(asks))))
    if isinstance(R, (Served, Exl3)):
        R.close()
    if isinstance(R, Engined):
        R.t.close()             # the engine's graphics memory is not PyTorch's: without this the next file finds the card full
    job.say(f"{name}: tests took {(time.time() - t0) / 60:.0f} min")
    return out


def rows(out):
    """[(test, [result of every model])]"""
    r = []
    for k in samples.KINDS:
        if any(k in o.get("text", {}) for o in out.values()):
            r.append((f"Same next word as the original, {k}", [f"{100 * o['text'][k]['same']:.1f}%" if "same" in o.get("text", {}).get(k, {}) else "100%" for o in out.values()]))
            r.append((f"Distance from the original, {k}", [f"{o['text'][k]['kl']:.4f}" if "kl" in o.get("text", {}).get(k, {}) else "0" for o in out.values()]))
            if any(o.get("text", {}).get(k, {}).get("dropped") for o in out.values()):
                r.append((f"Original wants a dropped word, {k}", [f"{100 * o['text'][k]['dropped']:.2f}%" if o.get("text", {}).get(k, {}).get("dropped") else "-" for o in out.values()]))
    name = {"HumanEval": "Python problems solved (HumanEval)", "GSM8K": "School maths (GSM8K)", "C++": "C++ programs that compile", "Java": "Java programs that compile", "ARC-Easy": "Science, easy (ARC-Easy)", "ARC-Challenge": "Science, hard (ARC-Challenge)", "MMLU": "General knowledge (MMLU)", "HellaSwag": "Common sense (HellaSwag)"}
    for part in ("python", "compile", "maths", "quiz"):
        for t in dict.fromkeys(t for o in out.values() for t in o.get(part, {})):
            r.append((name.get(t, t), [f"{o[part][t]['right']}/{o[part][t]['n']} ({100 * o[part][t]['right'] / o[part][t]['n']:.1f}%)" if t in o.get(part, {}) else "-" for o in out.values()]))
    return r


def report(out, size, job, path):
    """All results as a table on the screen, and as a page with the answers to read."""
    names, r, v = list(out), [("File size", [f"{size[n] / 1e6:.0f} MB" for n in out])], [o.get("speed", {}) for o in out.values()]
    for k, name, unit in (("memory", "Graphics memory while writing", "MB"), ("tokens", "Writing speed", "tokens/s"), ("reading", "Reading speed", "tokens/s")):
        rv = [s.get("ram", {}) for s in v]
        mb = next((s["mb"] for s in rv if s), 0)
        for x, more in ((v, ""), ([s.get("small", {}) for s in v], ", small mode"), (rv, f", {mb:.0f} MB for experts"), ([s.get("small", {}) for s in rv], f", small mode, {mb:.0f} MB for experts")):
            if any(k in s for s in x):
                r.append((name + more, [f"{s[k]:.0f} {unit}" if k in s else "-" for s in x]))
    r += rows(out)
    w = max(len(x[0]) for x in r) + 2
    c = [max([len(n)] + [len(x[1][i]) for x in r]) + 2 for i, n in enumerate(names)]
    print("\n" + " " * w + "".join(n.rjust(x) for n, x in zip(names, c)))
    for x in r:
        print(x[0].ljust(w) + "".join(v.rjust(k) for v, k in zip(x[1], c)))
    page = [f"# {os.path.basename(job.model)}: before and after", "", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    page += [f"| {a} | " + " | ".join(b) + " |" for a, b in r]
    if any(o.get("writer") == "engine" for o in out.values()):
        page += ["", "The mixture-of-experts files wrote their answers (maths, Python, compiling, the questions below) in the engine, one question at a time. "
                 "The original wrote layer by layer in PyTorch. Text and quiz scores come from PyTorch for all of them."]
    if any(o.get("writer") == "llama.cpp" for o in out.values()):
        page += ["", "The GGUF files wrote their answers in llama.cpp, from the same token numbers."]
    ans ={n: answers(f) for n in names if os.path.exists(f := os.path.join(job.path("results"), n + ".answers.json"))}
    if ans:
        page += ["", "# The same questions to every model", "", f"Every model always took its most likely next word. The questions are in {os.path.relpath(QUESTIONS, ROOT)}."]
        for i, q in enumerate(questions()):
            page += ["", f"## Question {i + 1}", "", "\n".join("> " + x for x in q.splitlines())]
            for n, a in ans.items():
                x = a.get(q)
                page += ["", f"### {n}", "", "(not answered yet: run the test again)" if x is None else x.strip() + ("\n```" if x.count("```") % 2 else "")]
    open(path, "w", encoding="utf-8").write("\n".join(page) + "\n")
    print(f"\nWith answers to read: {path}")
