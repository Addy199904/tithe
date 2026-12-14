"""Thin ctypes layer over the NVIDIA driver (nvcuda.dll) and, when available, NVRTC.

No CUDA toolkit and no torch needed at run time: kernels are compiled once to a cubin
that is cached next to the source, and afterwards only the display driver is used.
"""
import ctypes as C, hashlib, os, re, sys

_cu = None
CUresult = C.c_int
DevPtr = C.c_uint64


class CudaError(RuntimeError):
    pass


def _lib():
    global _cu
    if _cu is None:
        _cu = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
    return _cu


def ck(r, what=""):
    if r != 0:
        s = C.c_char_p()
        try:
            _lib().cuGetErrorString(r, C.byref(s))
        except Exception:
            pass
        raise CudaError(f"CUDA error {r} {s.value.decode() if s.value else ''} {what}")


class Context:
    """One CUDA context with explicit memory accounting."""

    def __init__(self, device=0, flags=0x04 | 0x10):  # blocking sync | lmem resize to max
        cu = _lib()
        ck(cu.cuInit(0), "cuInit")
        self.dev = C.c_int()
        ck(cu.cuDeviceGet(C.byref(self.dev), device))
        name = C.create_string_buffer(128)
        cu.cuDeviceGetName(name, 128, self.dev)
        self.name = name.value.decode()
        a, b = C.c_int(), C.c_int()
        cu.cuDeviceGetAttribute(C.byref(a), 75, self.dev)
        cu.cuDeviceGetAttribute(C.byref(b), 76, self.dev)
        self.arch = (a.value, b.value)
        cu.cuDeviceGetAttribute(C.byref(a), 16, self.dev)
        self.sms = a.value  # core groups (streaming multiprocessors)
        self.ctx = C.c_void_p()
        ck(cu.cuCtxCreate_v2(C.byref(self.ctx), flags, self.dev), "cuCtxCreate")
        self.allocated = 0
        self.peak = 0
        self.sizes = {}

    def mem_info(self):
        f, t = C.c_size_t(), C.c_size_t()
        ck(_lib().cuMemGetInfo_v2(C.byref(f), C.byref(t)))
        return f.value, t.value

    def alloc(self, n, label=""):
        p = DevPtr()
        ck(_lib().cuMemAlloc_v2(C.byref(p), C.c_size_t(max(int(n), 4))), f"alloc {n} {label}")
        self.sizes[p.value] = (int(n), label)
        self.allocated += int(n)
        self.peak = max(self.peak, self.allocated)
        return p.value

    def free(self, p):
        n, _ = self.sizes.pop(p)
        self.allocated -= n
        ck(_lib().cuMemFree_v2(DevPtr(p)))

    def host_alloc(self, n):
        """Page-locked system memory the GPU can address. Returns (host address, device address)."""
        h, d = C.c_void_p(), DevPtr()
        ck(_lib().cuMemHostAlloc(C.byref(h), C.c_size_t(int(n)), C.c_uint(2)), "host alloc")
        ck(_lib().cuMemHostGetDevicePointer_v2(C.byref(d), h, C.c_uint(0)), "host map")
        return h.value, d.value

    def host_free(self, h):
        ck(_lib().cuMemFreeHost(C.c_void_p(h)))

    def h2d(self, dst, arr, nbytes=None, src_off=0):
        """arr: numpy array (contiguous) or int address."""
        if isinstance(arr, int):
            addr, n = arr + src_off, nbytes
        else:
            addr, n = arr.ctypes.data + src_off, arr.nbytes if nbytes is None else nbytes
        if n:
            ck(_lib().cuMemcpyHtoD_v2(DevPtr(dst), C.c_void_p(addr), C.c_size_t(n)), "h2d")

    def d2h(self, arr, src):
        ck(_lib().cuMemcpyDtoH_v2(C.c_void_p(arr.ctypes.data), DevPtr(src), C.c_size_t(arr.nbytes)), "d2h")
        return arr

    def d2h_later(self, host, src, n):
        """Copy to page-locked memory (an address) in the order of the launches. Finished after the next sync."""
        ck(_lib().cuMemcpyDtoHAsync_v2(C.c_void_p(host), DevPtr(src), C.c_size_t(n), None), "d2h")

    def memset8(self, p, v, n):
        ck(_lib().cuMemsetD8_v2(DevPtr(p), C.c_ubyte(v), C.c_size_t(n)))

    def sync(self):
        ck(_lib().cuCtxSynchronize(), "sync")

    def module(self, image: bytes):
        return Module(image)

    def close(self):
        if self.ctx:
            _lib().cuCtxDestroy_v2(self.ctx)
            self.ctx = None


class Module:
    def __init__(self, image):
        self.m = C.c_void_p()
        self._image = C.create_string_buffer(image, len(image))
        ck(_lib().cuModuleLoadData(C.byref(self.m), self._image), "cuModuleLoadData")
        self.fns = {}

    def fn(self, name):
        if name not in self.fns:
            f = C.c_void_p()
            ck(_lib().cuModuleGetFunction(C.byref(f), self.m, name.encode()), name)
            self.fns[name] = f
        return self.fns[name]

    def launch(self, name, grid, block, *args, shared=0, stream=None):
        """args: ints are passed as 64-bit pointers when wrapped by P(), else int32; floats as f32."""
        f = self.fn(name)
        g = tuple(grid) + (1,) * (3 - len(grid)) if isinstance(grid, (tuple, list)) else (grid, 1, 1)
        b = tuple(block) + (1,) * (3 - len(block)) if isinstance(block, (tuple, list)) else (block, 1, 1)
        hold = []
        for a in args:
            if isinstance(a, P):
                hold.append(C.c_uint64(a.v))
            elif isinstance(a, float):
                hold.append(C.c_float(a))
            elif isinstance(a, C._SimpleCData) or isinstance(a, C.Structure):
                hold.append(a)
            else:
                hold.append(C.c_int(int(a)))
        arr = (C.c_void_p * len(hold))(*[C.cast(C.byref(h), C.c_void_p) for h in hold])
        ck(_lib().cuLaunchKernel(f, *map(C.c_uint, g), *map(C.c_uint, b), C.c_uint(shared), stream, arr, None), name)


class P:
    """Marks a device pointer kernel argument."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = int(v)


def _find_nvrtc():
    cands = []
    try:
        import importlib.util
        sp = importlib.util.find_spec("torch")
        if sp and sp.origin:
            cands.append(os.path.join(os.path.dirname(sp.origin), "lib"))
    except Exception:
        pass
    for d in cands:
        for n in ("nvrtc64_120_0.dll", "nvrtc64_112_0.dll"):
            p = os.path.join(d, n)
            if os.path.exists(p):
                return d, p
    return None, None


def compile_kernels(src: str, arch, opts=(), name="tithe.cu", ptx=False):
    """Returns (cubin for arch, or portable PTX text with ptx=True; compiler log)."""
    d, path = _find_nvrtc()
    if path is None:
        raise CudaError("NVRTC not found (only needed to rebuild kernels); ship the cached cubin instead")
    os.add_dll_directory(d)
    os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    for n in os.listdir(d):  # nvrtc looks its builtins up by bare name, so load them first
        if n.startswith("nvrtc-builtins") and n.endswith(".dll"):
            C.WinDLL(os.path.join(d, n))
    rtc = C.WinDLL(path)
    prog = C.c_void_p()
    ck(rtc.nvrtcCreateProgram(C.byref(prog), src.encode(), name.encode(), 0, None, None), "nvrtcCreate")
    o = [f"--gpu-architecture={'compute_' if ptx else 'sm_'}{arch[0]}{arch[1]}", "--std=c++17", "-use_fast_math", *opts]
    arr = (C.c_char_p * len(o))(*[x.encode() for x in o])
    r = rtc.nvrtcCompileProgram(prog, len(o), arr)
    n = C.c_size_t()
    rtc.nvrtcGetProgramLogSize(prog, C.byref(n))
    log = C.create_string_buffer(n.value)
    rtc.nvrtcGetProgramLog(prog, log)
    if r != 0:
        raise CudaError("kernel compile failed:\n" + log.value.decode(errors="replace"))
    kind = "PTX" if ptx else "CUBIN"
    getattr(rtc, f"nvrtcGet{kind}Size")(prog, C.byref(n))
    buf = C.create_string_buffer(n.value)
    ck(getattr(rtc, f"nvrtcGet{kind}")(prog, buf), "get" + kind)
    rtc.nvrtcDestroyProgram(C.byref(prog))
    return buf.raw, log.value.decode(errors="replace")


def cached_module(ctx, src, opts=(), cache_dir=None, tag="k", portable=False):
    """Kernels for this GPU: the cached build, else a fresh build (needs NVRTC, which ships with torch), else the portable version that any driver can finish itself."""
    h = lambda x: hashlib.sha256(x.encode()).hexdigest()[:16]
    cache_dir = cache_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cubin")
    os.makedirs(cache_dir, exist_ok=True)
    fn = os.path.join(cache_dir, f"{tag}_sm{ctx.arch[0]}{ctx.arch[1]}_{h(src + repr(opts) + repr(ctx.arch))}.cubin")
    any_gpu = os.path.join(cache_dir, f"{tag}_any_{h(src + repr(opts))}.ptx")
    if os.environ.get("TITHE_PTX") and os.path.exists(any_gpu):  # testing aid
        fn = any_gpu
    elif not os.path.exists(fn):
        try:
            img, log = compile_kernels(src, ctx.arch, opts)
            if log.strip("\0\n "):
                print(log, file=sys.stderr)
            with open(fn, "wb") as f:
                f.write(img)
        except CudaError:
            if not os.path.exists(any_gpu):
                raise
            fn = any_gpu
    if portable and not os.path.exists(any_gpu):     # portable: True for any card, or the oldest card generation, such as (8, 0)
        try:
            low, version = ((5, 0), b"6.3") if portable is True else (portable, b"7.0")
            img = re.sub(rb"\.version \d+\.\d+", b".version " + version, compile_kernels(src, low, opts, ptx=True)[0], count=1)  # nothing newer is used, so older drivers may load it
            with open(any_gpu, "wb") as f:
                f.write(img)
        except CudaError:
            pass
    with open(fn, "rb") as f:
        return Module(f.read())


def process_vram_bytes(pid=None):
    """Dedicated GPU memory Windows charges to this process (what Task Manager shows). None when the counter is not available."""
    if os.name != "nt":
        return None

    class Val(C.Structure):
        _fields_ = [("status", C.c_uint32), ("v", C.c_longlong)]

    class Item(C.Structure):
        _fields_ = [("name", C.c_wchar_p), ("val", Val)]
    pdh = C.WinDLL("pdh.dll"); q, c = C.c_void_p(), C.c_void_p(); key = f"pid_{pid or os.getpid()}_"
    if pdh.PdhOpenQueryW(None, None, C.byref(q)):
        return None
    try:
        if pdh.PdhAddEnglishCounterW(q, r"\GPU Process Memory(*)\Dedicated Usage", None, C.byref(c)) or pdh.PdhCollectQueryData(q):
            return None
        n, k = C.c_uint32(0), C.c_uint32(0); pdh.PdhGetFormattedCounterArrayW(c, 0x400, C.byref(n), C.byref(k), None); buf = C.create_string_buffer(max(1, n.value))
        if pdh.PdhGetFormattedCounterArrayW(c, 0x400, C.byref(n), C.byref(k), buf):
            return None
        a = C.cast(buf, C.POINTER(Item)); return sum(a[i].val.v for i in range(k.value) if (a[i].name or "").startswith(key))
    finally:
        pdh.PdhCloseQuery(q)
