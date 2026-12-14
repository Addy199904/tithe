"""What kind of model is it? Turns config.json into the few numbers the engine needs."""
import math

import numpy as np

from .. import Unsupported

# what transformers assumes when the file leaves a value out
BASE = dict(hidden_act="silu", rms_norm_eps=1e-6, rope_theta=1e4, partial_rotary_factor=1.0, max_position_embeddings=32768)
GEMMA = dict(head_dim=256, num_attention_heads=8, num_key_value_heads=4, query_pre_attn_scalar=256, sliding_window=4096)
FAMILIES = {
    "llama": {}, "mistral": dict(sliding_window=4096), "qwen2": {}, "qwen3": dict(head_dim=128), "phi3": dict(rms_norm_eps=1e-5, original_max_position_embeddings=4096),
    "gemma2": dict(GEMMA, final_logit_softcapping=30.0), "gemma3_text": dict(GEMMA, rope_theta=1e6, rope_local_base_freq=1e4),
    "olmo2": dict(rms_norm_eps=1e-5), "olmoe": dict(rms_norm_eps=1e-5), "qwen3_moe": dict(head_dim=128),
}
WHOLE = ("olmo2", "olmoe")     # questions and keys normalized as a whole, not head by head


def turns(p, hd, longest):
    """Rotary position code: turning speed of every pair of numbers, and a factor for cos and sin. p: rope_parameters of transformers."""
    n, kind = int(hd * p.get("partial_rotary_factor", 1.0)), p.get("rope_type", p.get("type", "default"))
    base, i = p["rope_theta"], np.arange(0, n, 2) / n
    f, by, old = 1 / base ** i, p.get("factor"), p.get("original_max_position_embeddings") or longest
    if kind in ("default", "dynamic"):               # "dynamic" only changes beyond the original length, which the engine does not offer
        return f, 1.0
    if kind == "linear":
        return f / by, 1.0
    if kind == "llama3":
        w = 2 * math.pi / f
        s = (old / w - p["low_freq_factor"]) / (p["high_freq_factor"] - p["low_freq_factor"])
        return np.where(w < old / p["high_freq_factor"], f, np.where(w > old / p["low_freq_factor"], f / by, (1 - s) * f / by + s * f)), 1.0
    if kind == "yarn":
        by = by or longest / old
        m = lambda a, b=1.0: 1.0 if a <= 1 else .1 * b * math.log(a) + 1.0
        c = p.get("attention_factor")
        if c is None:
            c = m(by, p["mscale"]) / m(by, p["mscale_all_dim"]) if p.get("mscale") and p.get("mscale_all_dim") else m(by)
        at = lambda r: n * math.log(old / (r * 2 * math.pi)) / (2 * math.log(base))
        lo, hi = at(p.get("beta_fast") or 32), at(p.get("beta_slow") or 1)
        if p.get("truncate", True):
            lo, hi = math.floor(lo), math.ceil(hi)
        lo, hi = max(lo, 0), min(hi, n - 1)
        keep = 1 - np.clip((np.arange(n // 2) - lo) / (hi - lo or .001), 0, 1)
        return f / by * (1 - keep) + f * keep, c
    if kind in ("longrope", "su"):                   # the short factors hold up to the original length
        by, c = by or longest / old, p.get("attention_factor")
        return f / np.array(p["short_factor"]), c if c is not None else 1.0 if by <= 1 else math.sqrt(1 + math.log(by) / math.log(old))
    raise Unsupported(f"position code {kind}")


class Spec:
    def __init__(self, c):
        """c: contents of config.json"""
        c = {**c, **c["text_config"]} if "text_config" in c else c
        t = self.kind = c.get("model_type")
        if t == "gemma3":
            t = self.kind = "gemma3_text"
        if t not in FAMILIES:
            raise Unsupported(f"model type {t}")
        c = {**BASE, **FAMILIES[t], **{k: v for k, v in c.items() if v is not None or k in ("sliding_window", "final_logit_softcapping")}}
        if c.get("use_bidirectional_attention") or c.get("pretraining_tp", 1) != 1 or c.get("clip_qkv"):
            raise Unsupported("unusual attention")
        gemma = t.startswith("gemma")
        self.D, self.NL, self.nh = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
        self.nk, self.hd = c.get("num_key_value_heads") or self.nh, c.get("head_dim") or self.D // self.nh
        self.eps, self.act = c["rms_norm_eps"], c.get("hidden_activation") or ("gelu_pytorch_tanh" if gemma else c["hidden_act"])
        self.plus, self.post = gemma, gemma                                 # normalization with 1 + w; a second one after every block
        self.qknorm, self.whole = t in ("qwen3", "gemma3_text", "qwen3_moe", *WHOLE), t in WHOLE
        self.after = t == "olmo2"                                           # only a normalization after every block, none in front
        self.post |= self.after
        # mixture of experts: how many per word, and whether their weights are scaled to add up to 1
        self.k, self.topnorm = c.get("num_experts_per_tok") or 0, bool(c.get("norm_topk_prob", False))
        if self.k > 16:
            raise Unsupported(f"{self.k} experts per word")
        self.emb = float(np.float32(self.D ** .5)) if gemma else 1.0
        if gemma:                                                           # these models were trained with the factor rounded to bfloat16
            self.emb = float((np.array([self.emb], np.float32).view(np.uint32) + 0x8000 >> 16 << 16).astype(np.uint32).view(np.float32)[0])
        self.scale = (c["query_pre_attn_scalar"] if gemma else self.hd) ** -.5
        self.cap = c.get("final_logit_softcapping") or 0.0
        # which layers only see the last few words
        w, slide = c.get("sliding_window") or 0, [False] * self.NL
        if c.get("layer_types"):
            slide = [x == "sliding_attention" for x in c["layer_types"]]
        elif t in ("mistral", "phi3"):
            slide = [True] * self.NL
        elif t in ("qwen2", "qwen3", "qwen3_moe") and c.get("use_sliding_window"):
            slide = [i >= c.get("max_window_layers", 28) for i in range(self.NL)]
        elif gemma:
            k = c.get("sliding_window_pattern") or (2 if t == "gemma2" else 6)
            slide = [(i + 1) % k > 0 for i in range(self.NL)]
        if t in ("qwen2", "qwen3", "qwen3_moe") and not c.get("use_sliding_window"):
            w = 0
        self.window = [w if s else 0 for s in slide]
        # position code, old and new way of writing it
        self.ctx, r = c["max_position_embeddings"], c.get("rope_parameters")
        if not r:
            r = {"rope_theta": c["rope_theta"], **(c.get("rope_scaling") or {})}
            if t == "gemma3_text":
                r = dict(full_attention=r, sliding_attention=dict(rope_theta=c["rope_local_base_freq"]))
        two = "full_attention" in r
        r = [r["full_attention"], r["sliding_attention"]] if two else [r]
        r = [{"partial_rotary_factor": c["partial_rotary_factor"], "original_max_position_embeddings": c.get("original_max_position_embeddings"), "rope_theta": c["rope_theta"], **{k: v for k, v in x.items() if v is not None}} for x in r]
        self.turns = [turns(x, self.hd, self.ctx) for x in r]
        self.rope = [int(two and s) for s in slide]
        for x in r:
            if x.get("rope_type", x.get("type")) in ("longrope", "su"):
                self.ctx = min(self.ctx, x["original_max_position_embeddings"])
        if self.act not in ("silu", "swish", "gelu_pytorch_tanh", "gelu_fast", "gelu", "relu"):
            raise Unsupported(f"activation {self.act}")
        if self.hd % 32 or self.nh % self.nk or self.nh // self.nk > min(32, 512 // self.hd * 8):
            raise Unsupported(f"attention heads of size {self.hd}")
        # names inside a layer
        a, m = "self_attn.", "mlp."
        self.qkv = [a + "qkv_proj"] if t == "phi3" else [a + "q_proj", a + "k_proj", a + "v_proj"]
        self.gate = [m + "gate_up_proj"] if t == "phi3" else [m + "gate_proj", m + "up_proj"]
        n = "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"
        self.norms = [(n[0], n[1]), (n[2], n[3])] if self.post else [(n[0], None), (n[1], None)]       # before and after attention, before and after the second block
        if self.after:
            self.norms = [(None, n[1]), (None, n[3])]
