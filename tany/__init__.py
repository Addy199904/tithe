"""TITHE for any text model: compress a Hugging Face model folder into one .tithe file and run it."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_old = os.path.join(os.path.dirname(ROOT), "tithe")                 # the Gemma version next door already holds the libraries and the test text
for _d in (os.path.join(ROOT, "pylibs"), os.path.join(_old, "pylibs")):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.append(_d)
DATA = next((d for d in (os.path.join(ROOT, "data"), os.path.join(_old, "data")) if os.path.isdir(d)), None)
os.environ.setdefault("HF_HUB_OFFLINE", "1")                        # nothing here ever goes online
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")               # llama.cpp's reader brings a second OpenMP runtime
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")                 # PyTorch on Windows otherwise keeps gigabytes of freed RAM for itself


class Unsupported(Exception):
    """This model or file cannot be used here, and why."""
