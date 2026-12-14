"""Command line: look, preview, compress, test, chat, page."""
import argparse
import json
import os
import re
import sys
import time

from . import ROOT, Unsupported

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def job(a):
    from . import card, steps
    if not card.plugged_in():
        print("The laptop runs on battery. Plug it in first: this takes hours at full power.")
        if not a.yes:
            sys.exit(1)
    j = steps.Job(a.model, a.profile, a.code, not a.all_words, a.protect)
    j.remove = getattr(a, "remove_experts", 0) / 100
    return j


def times(s):
    return s if s == "auto" else float(s)


def share(s):
    x = float(s.rstrip("%"))
    if not 0 <= x <= 75:
        raise argparse.ArgumentTypeError("between 0 and 75 percent")
    return x


def look(a):
    """What is in a model folder, and can it be compressed?"""
    from .hf import Model
    import torch
    M = Model(a.model)
    text = sum(M.files.nbytes(k) for u, v in M.unit.items() if u is not None for k in v)
    kinds, one = {}, lambda n: re.sub(r"\.experts\.\d+\.", ".experts.N.", n)          # all experts of a layer under one name
    for l in range(M.NL):
        for n in M.linears(l):
            k = kinds.setdefault(one(n), [0, 0])
            k[0] += 1
            k[1] += M.real[l].get_submodule(n).weight.numel()
    left = {}
    for l in range(M.NL):
        for n, p in M.real[l].named_parameters():
            if p.dim() > 1 and one(n).rpartition(".")[0] not in kinds:
                left[n] = left.get(n, 0) + p.numel()
    n = sum(x[1] for x in kinds.values())
    print(f"{os.path.basename(os.path.abspath(a.model))}: {M.cfg.model_type}, {M.files.total / 1e6:.0f} MB, {M.NL} layers" + (f" (32 bits per number; {M.files.base / 1e6:.0f} MB with 16)" if M.files.base < M.files.total else ""))
    print(f"  {n / 1e9:.2f} billion weights in the layers can be compressed: {', '.join(kinds)}")
    print(f"  word table: {M.emb.weight.shape[0]} words x {M.emb.weight.shape[1]}" + ("" if M.tied else ", plus a separate output table"))
    if M.moe:
        e = sum(v[1] for k, v in kinds.items() if ".experts." in k)
        print(f"  mixture of experts: {M.moe['experts']} experts per layer, {M.moe['per_word']} used per word"
              f"{', their weights rescaled to add up to 1' if M.moe['rescaled'] else ''}. The experts are {e / 1e9:.2f} billion weights, {100 * e / n:.0f}% of the layers")
    if M.files.base - text > 1e6:
        print(f"  {(M.files.base - text) / 1e6:.0f} MB are not part of the text model (images, sound) and will be left out")
    if left:
        print(f"  stay 16-bit in this version: {', '.join(left)} ({2 * sum(left.values()) / 1e6:.0f} MB)")
    M.check()
    print("  This model can be compressed.")


def preview(a, j=None):
    """What will be dropped, and how small it can get. Nothing is thrown away: the original files stay untouched."""
    from .steps import real
    j = j or job(a)
    a.times = j.auto() if a.times == "auto" else a.times
    t, p, _ = j.prepare(), j.plan(), j.pick(a.times)
    r = t["report"]
    print(f"\n{os.path.basename(j.model)}  ->  {a.times:g} times smaller, profile: {j.prof['name']}" + (f", your code: {j.code}" if j.code else ""))
    if p["base"] < p["original"]:
        print(f"\nThe original is stored with 32 bits per number. The sizes below are compared with its 16-bit size, {p['base'] / 1e6:.0f} MB.")
    if p["other"] > 1e6:
        print(f"\nLeft out: image and sound parts, {p['other'] / 1e6:.0f} MB")
    if r:
        print(f"\nWord pieces that will be dropped: {r['total'] - r['kept']:,} of {r['total']:,}")
        for k, v in r["dropped"].items():
            print(f"  {v['n']:7,}  {k:42s} {' '.join(v['examples'][:7])}")
        print(f"They make up {100 * r['lost_use']:.2f}% of the English and code samples. Dropped words still work, spelled from smaller pieces, but the model understands them worse.")
        print(f"Must-keep words are listed in {os.path.relpath(j.protect[0], ROOT)}. Add yours there, or use --protect FILE.")
    else:
        print("\nAll words stay.")
    if p.get("experts"):
        n, layers = len(next(e for e in p["experts"] if e)), sum(1 for e in p["experts"] if e)
        print(f"\nExperts: {n} per layer." + (f" {p['removed']} of {n * layers} are left out, {p['removed'] // layers} per layer: those whose answers count least (REAP score)."
              " The loss below does not include what removing them costs; only the tests can tell." if p.get("removed") else " All of them stay; --remove-experts leaves some out."))
        from . import chart
        os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
        f = chart.page(j.load("sensitivity.pt"), os.path.join(ROOT, "out", f"{os.path.basename(j.model)} experts.html"), os.path.basename(j.model))
        print(f"How the experts are used, layer by layer: {f}")
    print("\n  smaller    file     loss")
    for x in sorted({4, 4.5, 5, 5.5, 6, 7, a.times}):
        y = j.pick(x)
        print(f"  {x:5g}x {y['bytes'] / 1e6:6.0f} MB  {real(y['loss']):7.3f}" + ("   <- chosen" if x == a.times else ""))
    print("Loss: expected distance from the original's next-word predictions, 0 = identical. With a 1.5B coding model, 0.01 made no difference in the Python and maths tests, 0.03 cost some maths answers, and 0.09 also cost Python answers. Exact formulas can get lost even at 0.01.\n")
    return j


def compress(a):
    j = job(a)
    preview(a, j)
    out = a.out or os.path.join(ROOT, "out", f"{os.path.basename(j.model)}.tithe")
    if not a.yes and input("Compress now? " + (f"This replaces {out}. " if os.path.exists(out) else "") + "[y/n] ").strip().lower() not in ("y", "yes"):
        return
    j.compress(a.times)
    if a.tune:
        j.tune(a.tune)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    j.write(out)
    print(f"\nDone: {out}\nTry it:   tithe-any chat \"{out}\"\nTest it:  tithe-any test \"{a.model}\" \"{out}\"")


def test(a):
    from . import score
    from .hf import Files
    j, out, size = job(a), {}, {}
    for s in ["original"] + a.files:
        n = os.path.basename(s)
        size[n] = Files(a.model).total if s == "original" else sum(map(os.path.getsize, score.exl3_files(s))) if s.endswith(".exl3") else os.path.getsize(s)
        out[n] = score.run(s, j, a.parts.split(",") if a.parts else score.PARTS, a.llama, a.quick, a.slow, a.expert_memory)
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    score.report(out, size, j, os.path.join(ROOT, "out", f"{os.path.basename(j.model)} before and after.md"))


def opener(a):
    """Returns open(mode), which gives something with answer(). The engine runs the model if it can, else PyTorch does."""
    def original():
        from .run import Original
        R = Original(a.file)
        if R.m is None:
            raise ValueError("this model does not fit the graphics card without compression")
        if R.bits == 8:
            print("The model does not fit the card in 16 bits, so it runs with 8-bit weights.")
        R.mode = "original"
        return R

    def open_model(mode):
        if os.path.isdir(a.file):
            return original()
        from .talk import Talk
        try:
            R = Talk(a.file, mode, getattr(a, "expert_memory", None))
            small = R.mode == "small"
        except Unsupported as x:
            print(f"The engine does not know this kind of model ({x}). It runs in PyTorch, which is slower.")
            from .run import Runner, best_mode
            R = Runner(a.file, best_mode(a.file) if mode == "fast" else "small")
            small = R.mode == "small"
        if mode == "fast" and small:
            print("Unpacked, this model does not fit the card. It stays compressed.")
        return R
    return open_model


def chat(a):
    from . import card
    from .codec.cudrv import process_vram_bytes
    before = card.smi("memory.used") or 0
    R, msgs = opener(a)(a.mode), []
    fast = hasattr(R, "e")                                   # the engine, not PyTorch
    print(f"{os.path.basename(os.path.abspath(a.file))} loaded in {R.loaded:.1f} s" + (f", {R.mode} mode" if fast else "") + ". Type /new for a new conversation, /quit to stop.")
    while True:
        try:
            q = a.ask or input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if q in ("/quit", "/exit"):
            return
        if q == "/new":
            msgs = []
            continue
        if not q:
            continue
        msgs.append(dict(role="user", content=q))
        if a.stats:                                          # for measuring: the card needs a moment to reach full speed
            for _ in R.answer(msgs, 128):
                pass
        first, n, text = 0, 0, ""
        print("\nModel: ", end="", flush=True)
        try:
            for s in R.answer(msgs, a.max or (1 << 20 if fast else 1024)):
                print(s, end="", flush=True)
                first, text, n = first or time.time(), text + s, n + 1
        except KeyboardInterrupt:                            # stops the answer, not the program
            pass
        except ValueError as x:
            print(x)
            msgs.pop()
            continue
        speed = R.speed["wrote"] / max(R.speed["write_time"], 1e-9) if fast else (n - 1) / max(time.time() - first, 1e-9) if n > 1 else 0
        used, mine = (card.smi("memory.used") or 0) - before, process_vram_bytes() or 0
        print(f"\n[{speed:.0f} tokens/s, {mine / 2 ** 20:.0f} MB of graphics memory]")
        if a.stats:
            v = dict(tokens=speed, memory=used, mine=mine / 2 ** 20, loading=R.loaded, mode=R.mode, answer=n)
            if fast:
                t = time.perf_counter()
                R.e.feed((R.have * 1024)[:1024], 0)
                v.update(most=R.e.cx.peak >> 20, reading=1024 / (time.perf_counter() - t))
            else:
                import torch
                v["most"] = torch.cuda.max_memory_allocated() >> 20
            json.dump(v, open(a.stats, "w"))
        msgs.append(dict(role="assistant", content=text))
        if a.ask:
            return


def page(a):
    from .serve import serve
    print("Loading the model.", flush=True)
    serve(opener(a), a.file, a.mode, a.port, not a.no_browser)


def main():
    p = argparse.ArgumentParser(prog="tithe-any", description="Compress a Hugging Face text model into one small .tithe file.")
    s = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("look", look), ("preview", preview), ("compress", compress), ("test", test)):
        q = s.add_parser(name, help=(fn.__doc__ or {"compress": "Make the .tithe file. Shows the preview first and asks.", "test": "The same tests for the original and other files."}.get(name)).split("\n")[0])
        q.add_argument("model", help="model folder with config.json, tokenizer.json and .safetensors")
        q.set_defaults(fn=fn)
        if name != "look":
            q.add_argument("--profile", default="english-code", help="preset name or .json file (default: english-code)")
            q.add_argument("--code", help="folder with your own code; the model is fitted to it as well")
            q.add_argument("--protect", help="text file with words that must stay")
            q.add_argument("--all-words", action="store_true", help="do not drop any words")
            q.add_argument("--yes", action="store_true", help="do not ask")
        if name in ("preview", "compress"):
            q.add_argument("--times", type=times, default=5.5, help="how many times smaller (default 5.5), or auto")
            q.add_argument("--remove-experts", type=share, default=0, metavar="PERCENT", help="mixture of experts: leave out this share of the experts in every layer, the least useful first (0 to 75, default 0)")
        if name == "compress":
            q.add_argument("--tune", type=float, default=20, help="minutes of fine adjustment at the end (default 20, 0 = none)")
            q.add_argument("--out", help="name of the .tithe file")
        if name == "test":
            q.add_argument("files", nargs="*", help=".tithe or .gguf files to compare")
            q.add_argument("--parts", help="only some of: text,quiz,maths,python,compile,answers,speed")
            q.add_argument("--quick", action="store_true", help="a fifth of the questions")
            q.add_argument("--expert-memory", type=float, metavar="MB", help="mixture of experts: also measure the speed with only this much graphics memory for the experts")
            q.add_argument("--slow", action="store_true", help="an original that does not fit the card also takes the long writing tests (maths, Python, compiling), layer by layer: many hours")
            q.add_argument("--llama", default=os.path.join(os.path.dirname(ROOT), "llama.cpp"), help="llama.cpp folder, needed to read .gguf files")
    for name, fn, text in (("chat", chat, "Talk to a .tithe file here, or to the original model for comparison."), ("page", page, "The same in the browser.")):
        q = s.add_parser(name, help=text)
        q.add_argument("file", help=".tithe file or model folder")
        q.add_argument("--fast", dest="mode", action="store_const", const="fast", default="auto", help="unpack the model on the graphics card (normal if it fits)")
        q.add_argument("--small", dest="mode", action="store_const", const="small", help="keep the model compressed on the graphics card: slower, needs the least memory")
        q.add_argument("--expert-memory", type=float, metavar="MB", help="mixture of experts: graphics memory for the experts; the least used stay in main memory (default: all on the card)")
        q.set_defaults(fn=fn)
        if name == "chat":
            q.add_argument("--stats", help=argparse.SUPPRESS)
            q.add_argument("--ask", help="one question instead of a conversation")
            q.add_argument("--max", type=int, help="longest answer in word pieces")
        else:
            q.add_argument("--port", type=int, default=8091)
            q.add_argument("--no-browser", action="store_true", help="only print the address")
    v = sys.argv[1:] or ["-h"]
    if len(v) == 1 and os.path.exists(v[0]):              # dropped onto tithe-any.bat
        v = ["look" if os.path.isdir(v[0]) else "page", v[0]]
    a = p.parse_args(v)
    try:
        a.fn(a)
    except KeyboardInterrupt:
        print("\nStopped. Finished steps are kept; run the same command again to continue.")
    except Exception as x:
        if not isinstance(x, (Unsupported, ValueError, FileNotFoundError)) or os.environ.get("TITHE_DEBUG"):
            raise
        sys.exit(f"Sorry: {x}")


if __name__ == "__main__":
    main()
