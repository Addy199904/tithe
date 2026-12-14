"""Any text model that Hugging Face transformers can build, read one layer at a time.

The model is first built without memory ("meta" tensors). A layer gets its weights right before it is used and loses
them right after, so a model larger than the RAM still works. transformers' own rules translate the names in the file.
"""
import copy
import json
import math
import os
from collections import defaultdict

import torch
from torch import nn
from transformers import AttentionInterface, AttentionMaskInterface, AutoConfig, AutoModelForCausalLM, DynamicCache, StaticCache
from transformers import initialization as hf_init
from transformers.cache_utils import StaticLayer
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import WeightConverter, WeightRenaming, convert_and_load_state_dict_in_model, rename_source_key
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.modeling_utils import LoadStateDictConfig, PreTrainedModel
from transformers.utils import logging as hf_logging

from . import Unsupported, card  # noqa: F401

hf_logging.disable_progress_bar()
DT = torch.bfloat16
TYPES = dict(F64=torch.float64, F32=torch.float32, F16=torch.float16, BF16=torch.bfloat16, I64=torch.int64, I32=torch.int32, I16=torch.int16, I8=torch.int8, U8=torch.uint8, BOOL=torch.bool,
             F8_E4M3=torch.float8_e4m3fn, F8_E5M2=torch.float8_e5m2)


def shared_heads(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    """Attention where several query heads share one key/value head. While writing, transformers copies the shared heads at every step;
    here the query heads of a group become extra rows instead. For whole texts it picks a kernel that PyTorch on Windows only has in a slow
    version with huge tables; here the heads are copied once and the efficient kernel does the rest. Same numbers in both cases."""
    r, (B, H, q, d) = getattr(module, "num_key_value_groups", 1), query.shape
    causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
    if key.shape[1] * r == H and attention_mask is None and causal and key.shape[2] == q and q % 32 == 0:
        k, v = (x[:, :, None].expand(-1, -1, r, -1, -1).reshape(B, H, q, -1) for x in (key, value))
        if torch.is_grad_enabled():                # 16-bit gradients can be a third off in the first layer
            query, k, v = query.float(), k.float(), v.float()
        return nn.functional.scaled_dot_product_attention(query, k, v, is_causal=True, scale=scaling).to(value.dtype).transpose(1, 2).contiguous(), None
    if r == 1 or attention_mask is None or torch.is_grad_enabled() or key.shape[1] * r != H:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
    y = nn.functional.scaled_dot_product_attention(query.reshape(B, H // r, r * q, d), key, value, attn_mask=attention_mask.repeat(1, 1, r, 1), scale=scaling)
    return y.reshape(B, H, q, -1).transpose(1, 2).contiguous(), None


AttentionInterface.register("shared_heads", shared_heads)
AttentionMaskInterface.register("shared_heads", sdpa_mask)


class Slots(StaticLayer):
    """Keys and values of one layer in one block of memory. Only the filled part takes part in the attention."""

    def __init__(self, n):
        super().__init__(max_cache_len=n)
        self.n = 0

    def lazy_initialization(self, k, v):
        B, H, _, d = k.shape
        N, e = self.max_cache_len, v.shape[-1]
        x = torch.zeros(B * H * N * (d + e), dtype=k.dtype, device=k.device)
        self.keys, self.values = x[:B * H * N * d].view(B, H, N, d), x[B * H * N * d:].view(B, H, N, e)
        self.device, self.is_initialized = k.device, True

    def update(self, k, v, *a, **kw):
        if not self.is_initialized:
            self.lazy_initialization(k, v)
        i, self.n = self.n, self.n + k.shape[-2]
        self.keys[:, :, i:self.n], self.values[:, :, i:self.n] = k, v
        e = min(self.max_cache_len, -(-self.n // 32) * 32)
        return self.keys[:, :, :e], self.values[:, :, :e]

    def get_mask_sizes(self, q):
        return min(self.max_cache_len, -(-(self.n + q) // 32) * 32), 0

    def get_seq_length(self):
        return self.n


def new_cache(cfg, n):
    """Conversation memory for n tokens."""
    try:
        c = StaticCache(config=cfg, max_cache_len=n)
    except (KeyError, TypeError, ValueError):
        return DynamicCache(config=cfg)
    c.layers = [Slots(n) if type(x) is StaticLayer else x for x in c.layers]
    return c


@torch.no_grad()
def one_block(mod):
    """Move the weights of a layer into one block of memory. Many loose tensors would waste a tenth of the card."""
    ps = list({p.data_ptr(): p for p in mod.parameters()}.values())
    size = lambda p: -(-p.numel() * p.element_size() // 256) * 256
    x, o = torch.empty(sum(map(size, ps)), dtype=torch.uint8, device=ps[0].device), 0
    for p in ps:
        y = x[o:o + p.numel() * p.element_size()].view(p.dtype).view(p.shape)
        p.data = y.copy_(p)
        o += size(p)


class Stored:
    """A tensor in a .safetensors file. x[...] reads it. The safetensors library maps whole files into memory instead, and Windows
    counts all of that as used, which is too much for a model larger than the RAM."""

    def __init__(self, path, start, end, dtype, shape):
        self.path, self.start, self.size, self.kind, self.dtype, self.shape = path, start, end - start, dtype, TYPES.get(dtype), shape
        if self.dtype and self.size != math.prod(shape) * self.dtype.itemsize:
            raise ValueError("size and shape do not match")

    def __getitem__(self, i):
        if self.dtype is None:
            raise Unsupported(f"This model stores numbers as {self.kind}. Please use the 16-bit version.")
        x = torch.empty(self.size, dtype=torch.uint8)
        with open(self.path, "rb") as f:
            f.seek(self.start)
            if f.readinto(memoryview(x.numpy())) != self.size:
                raise Unsupported(f"{os.path.basename(self.path)} is damaged. Please download it again.")
        return x.view(self.dtype).view(self.shape)[i]


def contents(path):
    """Name -> tensor, from the table at the start of a .safetensors file."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if n + 8 > size:
            raise ValueError("cut off")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    if max((x["data_offsets"][1] for x in h.values()), default=0) + n + 8 > size:
        raise ValueError("cut off")
    return {k: Stored(path, *(n + 8 + o for o in h[k]["data_offsets"]), h[k]["dtype"], h[k]["shape"]) for k in sorted(h)}


class Files:
    """The .safetensors files of a model folder. Nothing is read until a tensor is asked for."""

    def __init__(self, folder):
        self.where = {}
        index = os.path.join(folder, "model.safetensors.index.json")
        if os.path.exists(os.path.join(folder, "model.safetensors")):         # some folders also hold the same weights in a second format
            names = ["model.safetensors"]
        elif os.path.exists(index):
            names = sorted(set(json.load(open(index, encoding="utf-8"))["weight_map"].values()))
        else:
            names = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))
        if not names:
            raise Unsupported(f"There are no .safetensors files in {folder}.")
        for f in names:
            try:
                self.where |= contents(os.path.join(folder, f))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                raise Unsupported(f"{f} is missing or damaged. Please download it again.") from None
        self.paths = [os.path.join(folder, f) for f in names]
        self.total, self.base = sum(map(os.path.getsize, self.paths)), sum(map(self.nbytes, self.where))
        self.base = self.total if self.base > .9 * self.total else self.base            # size with 16 bits per number; a few models are stored with 32

    def nbytes(self, k):
        """Size of a tensor with at most 16 bits per number."""
        x = self.where[k]
        return min(x.size, 2 * math.prod(x.shape))


class Rows8(nn.Module):
    """A matrix with 8-bit rows, only used when the original does not fit the card in 16 bits."""

    def __init__(self, lin):
        super().__init__()
        s = lin.weight.abs().amax(1, keepdim=True).float().clamp(min=1e-9) / 127
        self.q = torch.round(lin.weight.float() / s).to(torch.int8)
        self.s, self.bias = s[:, 0].to(lin.weight.dtype), lin.bias

    def forward(self, x):
        y = nn.functional.linear(x, self.q.to(x.dtype)) * self.s
        return y if self.bias is None else y + self.bias


class Stub(nn.Module):
    """Stands in for a layer: notes how it was called and passes the hidden states on (or replaces them)."""

    def __init__(self, real, owner, i):
        super().__init__()
        self.__dict__["real"], self.__dict__["owner"], self.i = real, owner, i

    def __getattr__(self, k):
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(self.__dict__["real"], k)

    def forward(self, h, *a, **k):
        o = self.owner
        o.calls.append((a, k))
        if o.inject is not None:
            h = o.inject
        else:
            o.first = h if self.i == 0 else o.first
        return (h,) if o.tuples else h


class Expert(nn.Module):
    """One expert of a mixture-of-experts layer as ordinary matrices, named as in the model files: down(act(gate(x)) * up(x))."""

    def __init__(self, D, I, act, dtype):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(D, I, bias=False, dtype=dtype), nn.Linear(D, I, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(I, D, bias=False, dtype=dtype)
        self.act_fn = act

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Experts(nn.ModuleList):
    """transformers keeps all experts of a layer in two 3D tensors. Here every expert is an Expert of its own, so the compressor sees
    ordinary matrices, and the hooks of an expert see only the words sent to it. Same call and same numbers as transformers' experts.
    Every expert runs, also with no words, so that one pass through the layer shows all of them."""

    def __init__(self, fused, dtype):
        E, I2, D = fused.gate_up_proj.shape
        super().__init__(Expert(D, I2 // 2, fused.act_fn, dtype) for _ in range(E))
        self.tally = None           # set to {} to count how often each expert is chosen, and its REAP score
        self.keep = None            # numbers of the experts that are left after cutting

    def forward(self, h, top_k_index, top_k_weights):
        out, t = torch.zeros_like(h), self.tally
        if t is not None and not t:
            t |= dict(count=torch.zeros(len(self), device=h.device), reap=torch.zeros(len(self), device=h.device), words=0)
        for e in range(len(self)) if self.keep is None else self.keep:
            x = self[e]
            pos, tok = torch.where((top_k_index == e).T)               # the order transformers uses
            x.rows = tok                                                # which words reached it, for the statistics of its matrices
            w = top_k_weights[tok, pos, None]
            y = x(h[tok])
            if t is not None:                                           # REAP: router weight x size of the expert's output
                t["count"][e] += len(tok)
                t["reap"][e] += (w[:, 0].float() * y.float().norm(dim=-1)).sum()
            out.index_add_(0, tok, (y * w).to(out.dtype))
        if t is not None:
            t["words"] += len(h)
        return out


def cut_router(gate, keep):
    """The router of a layer chooses only among the experts in keep, as if the others had never existed: its rows for them are left
    out of the softmax. It still answers with the original expert numbers. None: all experts again."""
    if keep is None:
        gate.__dict__.pop("forward", None)
        return
    real, keep = type(gate).forward, torch.as_tensor(keep)

    def forward(h):
        full = gate._parameters["weight"]
        k = keep.to(full.device)
        gate._parameters["weight"] = full[k]
        try:
            logits, scores, idx = real(gate, h)
        finally:
            gate._parameters["weight"] = full
        return logits, scores, k[idx]
    gate.forward = forward


def routed(layer, n):
    """Positions of the words that reached the expert owning matrix n of a layer, or None for ordinary matrices."""
    box = layer.get_submodule(n.rpartition(".")[0]) if "." in n else layer
    return box.rows if isinstance(box, Expert) else None


def fused_experts(m):
    """(name, module) of every block of fused experts in a model."""
    return [(n, x) for n, x in m.named_modules() if isinstance(getattr(x, "gate_up_proj", None), nn.Parameter) and isinstance(getattr(x, "down_proj", None), nn.Parameter)
            and x.gate_up_proj.dim() == 3]


class Model:
    """layer(i) runs with weights between load(i) and drop(i). start() and finish() run everything before and after the layers."""

    def __init__(self, folder, dtype=DT, device="cuda"):
        self.folder, self.dtype, self.device = folder, dtype, device
        if not os.path.exists(os.path.join(folder, "config.json")):
            raise Unsupported(f"{folder} is not a Hugging Face model folder: config.json is missing.")
        self.files = Files(folder)
        kind = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")).get("model_type")
        if kind not in CONFIG_MAPPING:
            raise Unsupported(f"This version of transformers does not know the model type {kind}.")
        self.cfg = AutoConfig.from_pretrained(folder)
        if getattr(self.cfg, "quantization_config", None):
            raise Unsupported("This model is already quantized. Please use the original 16-bit version.")
        self.build(self.cfg)
        self.map_names()
        self.calls, self.inject, self.first, self.tuples, self.any_id = [], None, None, False, 0
        self.load(-1)
        self.emb, self.head = self.m.get_input_embeddings(), self.m.get_output_embeddings()
        self.tied = self.head is not None and self.head.weight is self.emb.weight
        self.big_tables = self.emb.weight.numel() * (1 if self.tied or self.head is None else 2) * 2 > 1.5e9    # 7B: 2.2 GB; 1.5B: 0.47 GB

    def tables_to(self, dev):
        """Word table and output table to dev ("cpu" while layers are coded: a 7B's two take 2.2 GB of the card)."""
        for x in (self.emb, self.head):
            if x is not None:
                x.to(dev)
        if dev == "cpu":
            torch.cuda.empty_cache()

    def build(self, cfg):
        self.m = skeleton(cfg, self.dtype)
        lists = [(sum(p.numel() for p in x.parameters()), n, x) for n, x in self.m.named_modules() if isinstance(x, nn.ModuleList)]
        if not lists:
            raise Unsupported("I could not find the layers of this model.")
        _, self.lname, self.layers = max(lists, key=lambda t: t[0])
        self.moe = None
        for n, x in fused_experts(self.m):                                    # mixture of experts: one module per expert
            with torch.device("meta"):
                parent, _, leaf = n.rpartition(".")
                setattr(self.m.get_submodule(parent), leaf, Experts(x, self.dtype))
            self.moe = dict(experts=x.gate_up_proj.shape[0], per_word=getattr(cfg, "num_experts_per_tok", None), rescaled=bool(getattr(cfg, "norm_topk_prob", False)))
        self.parent = self.m.get_submodule(self.lname.rpartition(".")[0])
        self.real = list(self.layers)
        owners = [x for n, x in self.m.named_modules() if isinstance(x, PreTrainedModel) and self.lname.startswith(n)]
        self.owner_init = owners[-1]._init_weights
        self.NL = len(self.real)

    def map_names(self):
        """Which tensors of the file belong to which layer (-1 = outside the layers, None = not part of the text model)."""
        self.rules = get_model_conversion_mapping(self.m)
        if self.moe:                         # the experts are read one by one, under their names in the file, not fused
            self.rules = [x for x in self.rules if not (isinstance(x, WeightConverter) and any(".experts." in p for p in [*x.source_patterns, *x.target_patterns]))]
        ren = [x for x in self.rules if isinstance(x, WeightRenaming)]
        con = [x for x in self.rules if isinstance(x, WeightConverter)]
        meta, pre = self.m.state_dict(), self.m.base_model_prefix
        self.unit, self.target, got = defaultdict(list), {}, set()
        for k in self.files.where:
            t, src = rename_source_key(k, ren, con, pre, meta)
            if t not in meta and k in meta:
                t, src = rename_source_key(k, [], [], base_model_prefix=pre, meta_state_dict=meta)
            u = None if t not in meta else int(t[len(self.lname) + 1:].split(".")[0]) if t.startswith(self.lname + ".") else -1
            self.unit[u].append(k)
            self.target[k] = t
            got.add(t)
        tied = set(getattr(self.m, "all_tied_weights_keys", None) or {})
        fused = any(isinstance(x, WeightConverter) and x._was_used for x in con)
        self.missing = [k for k in meta if k not in got and k not in tied and not fused]
        if self.missing:
            raise Unsupported(f"{len(self.missing)} weights of this model are not in its files, for example {self.missing[0]}.")

    # ------------------------------------------------------------ weights
    def module(self, u):
        return self.real[u]

    def load(self, u):
        """Give layer u (or everything outside the layers, -1) its weights."""
        state = {k: self.files.where[k] for k in self.unit[u]}
        c = LoadStateDictConfig(device_map={"": self.device}, dtype=self.dtype, weight_mapping=self.rules)
        kept = self.park()
        info, _ = convert_and_load_state_dict_in_model(self.m, state, c)
        self.unpark(kept)
        if info.error_msgs or info.conversion_errors:
            raise Unsupported(f"transformers could not load this model: {(info.error_msgs or list(info.conversion_errors.values()))[0]}")
        mods = self.real[u].modules() if u >= 0 else [x for n, x in self.m.named_modules() if not n.startswith(self.lname + ".")]
        self.buffers(mods)
        if u < 0:
            self.m.tie_weights()
        (self.real[u] if u >= 0 else self.m).requires_grad_(False)          # transformers turns it on while loading
        return self.real[u] if u >= 0 else None

    def park(self):
        """The real layers must be in place while weights are loaded by name."""
        kept = list(self.layers)
        for i, x in enumerate(self.real):
            self.layers[i] = x
        return kept

    def unpark(self, kept):
        for i, x in enumerate(kept):
            self.layers[i] = x

    @torch.no_grad()
    def buffers(self, mods):
        """Constants that are not stored in the file (rotary frequencies, embedding scales) are computed by the model's own code."""
        for x in mods:
            own = [(n, b) for n, b in x.named_buffers(recurse=False) if b is not None and b.is_meta]
            if own:
                for n, b in own:
                    x._buffers[n] = torch.zeros(b.shape, dtype=b.dtype, device=self.device)
                with hf_init.guard_torch_init_functions():
                    for p in x.parameters(recurse=False):
                        p._is_hf_initialized = True
                    self.owner_init(x)

    def drop(self, u):
        """Take the weights of layer u away again."""
        self.real[u].to("meta")

    def experts(self, u):
        """(router, experts) of layer u, or None for a layer without experts."""
        ex = next((x for x in self.real[u].modules() if isinstance(x, Experts)), None)
        if ex is None:
            return None
        box = next(m for m in self.real[u].modules() if any(c is ex for c in m.children()))
        gate = next((c for c in box.children() if c is not ex and isinstance(getattr(c, "weight", None), nn.Parameter) and c.weight.shape[0] == len(ex)), None)
        if gate is None:
            raise Unsupported("I could not find the router of this mixture-of-experts model.")
        return gate, ex

    def cut(self, keep):
        """Leaves out experts: keep[u] lists the experts that stay in layer u (None: all of them, in every layer)."""
        for u in range(self.NL):
            if (x := self.experts(u)) is not None:
                k = None if keep is None or keep[u] is None else sorted(keep[u])
                if k is not None and len(k) < (self.moe["per_word"] or 1):
                    raise ValueError(f"At least {self.moe['per_word']} experts per layer must stay: every word uses that many.")
                cut_router(x[0], k)
                x[1].keep = k

    # ------------------------------------------------------------ running
    def stubs(self):
        for i, x in enumerate(self.real):
            self.layers[i] = Stub(x, self, i)

    def through(self, **kw):
        """One pass through the model with the layers stubbed out."""
        self.calls, kept = [], list(self.layers)
        self.stubs()
        try:
            return self.m(**{"use_cache": False, **kw})          # a caller that writes layer by layer passes its conversation memory
        finally:
            self.unpark(kept)

    def start(self, ids, **kw):
        """Token ids [B, T] -> hidden states entering the first layer, and for every layer the arguments it is called with."""
        self.inject = None
        kw = dict(kw, input_ids=ids.to(self.device), logits_to_keep=1)
        try:
            self.through(**kw)
            ok = self.first.dim() == 3 and len(self.calls) == self.NL
        except (IndexError, TypeError, ValueError, RuntimeError):
            ok = False
        if not ok:                         # this family returns tuples from its layers
            self.tuples = not self.tuples
            self.through(**kw)
        h, self.first = self.first, None
        return h, self.calls

    def layer(self, i, h, call):
        a, k = call
        y = self.real[i](h, *a, **k)
        return y if torch.is_tensor(y) else y[0]

    def finish(self, h):
        """Hidden states [N, D] after the last layer -> logits [N, V]. Gradients flow through."""
        self.inject = h[None].to(self.dtype)
        try:
            return self.through(input_ids=torch.full((1, len(h)), self.any_id, device=self.device)).logits[0].float()
        finally:
            self.inject = None

    def fits(self):
        """Can the whole model be on the card at once? 16 or 8: yes, with so many bits per weight. 0: no."""
        coded = sum(self.real[l].get_submodule(n).weight.numel() for l in range(self.NL) for n in self.linears(l))
        n, room = 2 * sum(p.numel() for p in self.m.parameters()), card.limit() - 600e6
        return 16 if n < room else 8 if n - coded < room else 0

    def whole(self, bits=16):
        """Load every layer and return the ordinary transformers model."""
        for i in range(self.NL):
            if next(self.real[i].parameters()).is_meta:
                L = self.load(i)
                if bits == 16:
                    one_block(L)
                for n in self.linears(i) if bits == 8 else ():
                    o = L.get_submodule(n.rpartition(".")[0]) if "." in n else L
                    setattr(o, n.rpartition(".")[2], Rows8(L.get_submodule(n)))
                torch.cuda.empty_cache()
        return self.m

    # ------------------------------------------------------------ structure
    def linears(self, i=0):
        """Names of the matrices in layer i that will be compressed."""
        return [n for n, x in self.real[i].named_modules() if isinstance(x, nn.Linear) and x.weight.numel() >= 4096 and x.in_features % 4 == 0]

    def check(self):
        """Stops early, with the reason, if this model could not be compressed well."""
        coded = sum(self.real[l].get_submodule(n).weight.numel() for l in range(self.NL) for n in self.linears(l))
        all_ = sum(p.numel() for l in self.real for p in l.parameters() if p.dim() > 1)
        if coded < .95 * all_:
            raise Unsupported(f"Only {100 * coded / all_:.0f}% of this model's layers are ordinary matrices. Mixture-of-experts and GPT-2 style models are not supported yet.")
        w = max((self.real[l].get_submodule(n).weight.shape for l in range(self.NL) for n in self.linears(l)), key=lambda s: s[1])
        from .codec.trellis import WIDE
        squares = 1 if w[1] > WIDE else 2                 # wide input statistics are factored in place (codec/trellis.chol_)
        need, have = 4 * squares * w[1] ** 2 + 24 * w[0] * w[1], torch.cuda.get_device_properties(0).total_memory - 600e6
        if need > have:
            raise Unsupported(f"The layers of this model are too wide for this graphics card: compressing them needs about {need / 1e9:.1f} GB, {have / 1e9:.1f} GB can be used.")

    def groups(self, i, h, call):
        """Matrices that receive the same input are coded together. Found by watching one pass through the layer."""
        seen, order, hooks = {}, [], []
        names = {self.real[i].get_submodule(n): n for n in self.linears(i)}

        def note(mod, args):
            x = args[0]
            key = (x.data_ptr(), tuple(x.shape), id(x))
            if names[mod] not in [n for g in order for n in g]:
                if key not in seen:
                    seen[key] = len(order)
                    order.append([])
                    keep.append(x)
                order[seen[key]].append(names[mod])
        keep = []
        for mod in names:
            hooks.append(mod.register_forward_pre_hook(note))
        with torch.no_grad():
            self.layer(i, h, call)
        for k in hooks:
            k.remove()
        return order


def skeleton(cfg, dtype=DT):
    """The model without weights. A few families have no fast attention and fall back to the plain one."""
    for kw in (dict(attn_implementation="sdpa"), {}):
        try:
            with torch.device("meta"):
                m = AutoModelForCausalLM.from_config(copy.deepcopy(cfg), dtype=dtype, **kw).eval().requires_grad_(False)
            if kw:
                m.set_attn_implementation("shared_heads")
            return m
        except ValueError as x:
            if "attention implementation" not in str(x) or not kw:
                raise
