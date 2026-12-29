"""The compiler decorator used everywhere, with a cache that cannot go stale.

Numba's own cache only notices edits to the file a function lives in. Our functions
call across files and bake the board in, so an edited rule could keep running its old
version. The cache folder is therefore named after the contents of all compiled sources.
"""
import hashlib
from pathlib import Path

import numba

from engine.cores import use_fast_cores

ROOT = Path(__file__).resolve().parent.parent
_SOURCES = ("board/*.py", "board/*.txt", "engine/*.py", "bots/*.py", "sim/*.py")


def source_digest(root, only=None):
    """A fingerprint of the compiled sources, or of just the folders named in `only`."""
    digest = hashlib.sha256()
    for pattern in _SOURCES:
        if only and pattern.split("/")[0] not in only:
            continue
        for path in sorted(Path(root).glob(pattern)):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


use_fast_cores()  # everything heavy imports this module first
numba.config.CACHE_DIR = str(ROOT / ".numba_cache" / source_digest(ROOT))


def njit(function=None, **options):
    if function is None:
        return lambda f: njit(f, **options)
    return numba.njit(cache=True, **options)(function)
