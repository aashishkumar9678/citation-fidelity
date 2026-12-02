"""
Verify the machine is ready before you run anything real. Works on Windows,
macOS and Linux, and prints the fix for your system when something is wrong.

    python scripts/check_setup.py          # packages, device, project files
    python scripts/check_setup.py --full   # also test the network and load models

Run the plain version first. If anything is red, fix it before going further --
every failure here becomes a much more confusing failure later in the pipeline.

Run --full once before a demo: it downloads every model and warms the API
cache, so the demo itself runs fast.
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, BAD, WARN = "  [ok]  ", "  [FAIL]", "  [warn]"

SYSTEM = platform.system()            # "Windows", "Darwin" (macOS) or "Linux"
IS_WIN, IS_MAC = SYSTEM == "Windows", SYSTEM == "Darwin"

# Shell commands differ by OS; every hint below picks the right one.
ACTIVATE = r".venv\Scripts\activate" if IS_WIN else "source .venv/bin/activate"
COPY_ENV = "copy .env.example .env" if IS_WIN else "cp .env.example .env"
PYTHON = "python" if IS_WIN else "python3"

MIN_PY, MAX_TESTED_PY = (3, 10), (3, 14)


def check_python() -> bool:
    v = sys.version_info
    ok = v[:2] >= MIN_PY
    print(f"{OK if ok else BAD} Python {v.major}.{v.minor}.{v.micro} ({sys.executable})")
    if not ok:
        if IS_WIN:
            print("         Need 3.10 or newer. Install Python 3.12 from python.org")
            print("         and tick 'Add python.exe to PATH' in the installer.")
        elif IS_MAC:
            print("         Need 3.10 or newer: brew install python@3.12")
        else:
            print("         Need 3.10 or newer: sudo apt install python3.12 python3.12-venv")
    elif v[:2] > MAX_TESTED_PY:
        print(f"{WARN} Newer than {MAX_TESTED_PY[0]}.{MAX_TESTED_PY[1]}, the newest "
              "version tested; PyTorch may not support it yet.")
    return ok


def check_platform() -> None:
    name = {"Darwin": "macOS", "Windows": "Windows"}.get(SYSTEM, SYSTEM)
    release = platform.mac_ver()[0] if IS_MAC else platform.release()
    print(f"{OK} {name} {release} on {platform.machine()}")
    if IS_MAC and platform.machine() != "arm64" and "arm" in platform.processor().lower():
        print("         ! Python is running under Rosetta (x86_64), so the Apple")
        print("           GPU will not be used. Install a native arm64 Python.")


def check_venv() -> None:
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv:
        print(f"{OK} virtual environment active")
    else:
        print(f"{WARN} no virtual environment active. Create and activate one:")
        print(f"         {PYTHON} -m venv .venv")
        print(f"         {ACTIVATE}")
        if IS_WIN:
            print("         (PowerShell refusing to run the script? Once, run:")
            print("          Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)")


def total_ram_gb() -> float | None:
    try:
        if IS_WIN:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            stat = MemoryStatus()
            stat.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullTotalPhys / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:                                # noqa: BLE001
        return None


def check_resources() -> None:
    print("\nMemory and disk")
    ram = total_ram_gb()
    if ram is None:
        print(f"{WARN} could not read total memory")
    elif ram >= 16:
        print(f"{OK} {ram:.0f} GB RAM")
    else:
        print(f"{WARN} {ram:.0f} GB RAM. Enough for corpus, BM25, analysis and the")
        print("         dashboard; generating with the 3B model needs about 16 GB")
        print("         or a GPU. Use notebooks/run_on_colab.ipynb for generation.")

    free = shutil.disk_usage(Path.home()).free / 1e9
    print(f"{OK if free >= 15 else WARN} {free:.0f} GB free disk"
          + ("" if free >= 15 else " - models and PyTorch need about 15 GB"))


def check_packages() -> tuple[bool, bool]:
    core = ["pandas", "numpy", "requests", "matplotlib", "rank_bm25", "rapidfuzz"]
    heavy = ["torch", "transformers", "sentence_transformers"]
    optional = ["bibtexparser"]

    core_ok = True
    print("\nCore packages")
    for name in core:
        try:
            m = importlib.import_module(name)
            print(f"{OK} {name} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"{BAD} {name} is missing")
            core_ok = False
    if not core_ok:
        print("         pip install -r requirements-core.txt")

    heavy_ok = True
    print("\nModel packages (needed for the dense arms and the support check)")
    for name in heavy:
        try:
            m = importlib.import_module(name)
            print(f"{OK} {name} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"{BAD} {name} is missing")
            heavy_ok = False
    if not heavy_ok:
        print("         pip install -r requirements-full.txt")

    print("\nOptional")
    for name in optional:
        try:
            m = importlib.import_module(name)
            print(f"{OK} {name} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"{WARN} {name} not installed - BibTeX exports cannot be read")

    return core_ok, heavy_ok


def check_device() -> None:
    print("\nCompute device")
    try:
        from src.device import describe_device, pick_device
    except ImportError as e:
        print(f"{BAD} cannot import src/device.py: {e}")
        return

    dev = pick_device()
    print(f"{OK if dev != 'cpu' else WARN} {describe_device()}")

    if dev == "cpu":
        print("         Everything still works, just slower.")
        try:
            import torch
        except ImportError:
            return
        # An NVIDIA card with a CPU-only PyTorch is the usual Windows/Linux
        # trap: plain "pip install torch" there installs the CPU build.
        if not IS_MAC and shutil.which("nvidia-smi") and not torch.cuda.is_available():
            print(f"{WARN} An NVIDIA GPU is present but this PyTorch is CPU-only"
                  f" (torch {torch.__version__}). Reinstall the CUDA build:")
            print("         pip uninstall -y torch")
            print("         pip install torch --index-url "
                  "https://download.pytorch.org/whl/cu126")
        if IS_MAC and getattr(torch.backends, "mps", None) is not None \
                and not torch.backends.mps.is_built():
            print("         This PyTorch build has no Metal support:")
            print("         pip install --upgrade --force-reinstall torch")
    else:
        # A tiny real computation: is_available() can be true while the first
        # actual operation fails on a broken install.
        try:
            import torch
            x = torch.ones(3, 3, device=dev) @ torch.ones(3, 3, device=dev)
            assert float(x[0][0]) == 3.0
            print(f"{OK} test computation on {dev} works")
        except Exception as e:                       # noqa: BLE001
            print(f"{BAD} {dev} present but a test computation failed: {e}")


def check_project() -> bool:
    print("\nProject files")
    import config

    ok = True
    for label, path in [("topics", config.TOPICS_FILE),
                        ("raw exports dir", config.RAW_DIR)]:
        exists = path.exists()
        print(f"{OK if exists else BAD} {label}: {path.relative_to(ROOT)}")
        ok = ok and exists

    n_raw = len(list(config.RAW_DIR.glob("*.csv"))) + \
        len(list(config.RAW_DIR.glob("*.bib")))
    print(f"{OK if n_raw else WARN} {n_raw} export file(s) in data/raw/")

    for label, path, fix in [
        ("corpus", config.CORPUS_JSONL, "python src/prepare_corpus.py"),
        ("bm25 index", config.INDEX_DIR / "bm25.pkl", "python src/build_indexes.py"),
        ("dense index", config.INDEX_DIR / "dense.npy", "python src/build_indexes.py"),
    ]:
        built = path.exists()
        print(f"{OK if built else WARN} {label}: "
              + ("built" if built else f"not built yet - run: {fix}"))

    env = ROOT / ".env"
    if not env.exists():
        print(f"{WARN} no .env file. Create it, then paste your key into it:")
        print(f"         {COPY_ENV}")
    if config.OPENALEX_API_KEY:
        print(f"{OK} OPENALEX_API_KEY is set")
    else:
        print(f"{WARN} OPENALEX_API_KEY is not set. Get a free key at")
        print("         https://help.openalex.org/api/authentication/ and put it in")
        print("         .env; without one, many citations come back unchecked.")
    print(f"{OK if config.CONTACT_EMAIL else WARN} CONTACT_EMAIL "
          + ("is set" if config.CONTACT_EMAIL else "not set in .env (optional)"))

    return ok


def check_network() -> None:
    print("\nScholarly APIs (needed for --verify live)")
    import requests

    import config
    key = {"api_key": config.OPENALEX_API_KEY} if config.OPENALEX_API_KEY else {}
    for name, url, params in [
        ("OpenAlex", "https://api.openalex.org/works",
         {"search": "attention", "per-page": 1, **key}),
        ("Crossref", "https://api.crossref.org/works",
         {"query.bibliographic": "attention", "rows": 1}),
    ]:
        try:
            r = requests.get(url, params=params, timeout=25)
            print(f"{OK if r.status_code == 200 else BAD} {name}: HTTP {r.status_code}")
            if r.status_code == 429:
                print("         Daily limit reached. Add an OPENALEX_API_KEY to .env.")
        except Exception as e:                       # noqa: BLE001
            print(f"{BAD} {name}: {type(e).__name__}")
            print("         Live verification will not work without this. Check")
            print("         the internet connection, proxy or firewall.")


def check_models() -> None:
    """Load every model once. Slow the first time; cached afterwards."""
    import config
    from src.device import pick_device
    dev = pick_device()

    print("\nModel downloads (first run is slow, then cached)")

    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer
        print(f"  loading embedder {config.EMBEDDING_MODEL} ...")
        m = SentenceTransformer(config.EMBEDDING_MODEL, device=dev)
        v = m.encode(["a test sentence"], convert_to_numpy=True)
        print(f"{OK} embedder works, dimension {v.shape[1]}")

        print(f"  loading reranker {config.RERANKER_MODEL} ...")
        CrossEncoder(config.RERANKER_MODEL, device=dev)
        print(f"{OK} reranker works")

        print(f"  loading NLI model {config.NLI_MODEL} ...")
        from src.verify import SupportChecker
        sc = SupportChecker()
        r = sc.check("Transformers use self-attention.",
                     "The Transformer architecture relies entirely on "
                     "self-attention mechanisms to draw global dependencies.")
        print(f"{OK} NLI works, test claim scored: {r}")
    except Exception as e:                           # noqa: BLE001
        print(f"{BAD} {type(e).__name__}: {e}")

    try:
        print(f"  loading generator {config.GENERATOR_MODEL} ...")
        print("  (this is the big one, several GB on first run)")
        from src.generate import HFGenerator
        g = HFGenerator()
        out = g.generate("Reply with exactly the word: ready", 1)
        print(f"{OK} generator works on {g.device}, replied {out[:40]!r}")
    except Exception as e:                           # noqa: BLE001
        print(f"{BAD} generator: {type(e).__name__}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true",
                    help="also test the network and download every model")
    args = ap.parse_args()

    print("=" * 62)
    print("SETUP CHECK")
    print("=" * 62)

    py_ok = check_python()
    check_platform()
    check_venv()
    check_resources()
    core_ok, heavy_ok = check_packages()
    check_device()
    proj_ok = check_project()

    if args.full:
        check_network()
        if heavy_ok:
            check_models()

    print("\n" + "=" * 62)
    if py_ok and core_ok and proj_ok:
        print("Ready. Test the study on two topics:")
        print("  python src/run_study.py --arm all --backend hf --verify live --limit 2")
        print("Or check the plumbing without models or network:")
        print("  python src/run_study.py --arm all --backend mock --verify offline --limit 2 --run-id smoke")
        if not heavy_ok:
            print("\n(Model packages missing, so only the 'none' and 'bm25'")
            print(" arms will run. Install requirements-full.txt for the dense")
            print(" arms and the support check.)")
    else:
        print("Fix the [FAIL] lines above before continuing.")
    print("=" * 62)


if __name__ == "__main__":
    main()
