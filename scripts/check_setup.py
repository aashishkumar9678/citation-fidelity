"""
Verify the machine is ready before you run anything real.

    python scripts/check_setup.py          # packages, device, project files
    python scripts/check_setup.py --full   # also test the network and load models

Run the plain version first. If anything is red, fix it before going further --
every failure here becomes a much more confusing failure later in the pipeline.

Run --full once the night before a demo: it downloads every model and warms the
API cache, so the demo itself runs fast and offline-ish.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OK, BAD, WARN = "  [ok]  ", "  [FAIL]", "  [warn]"


def check_python() -> bool:
    v = sys.version_info
    ok = v >= (3, 10)
    print(f"{OK if ok else BAD} Python {v.major}.{v.minor}.{v.micro}")
    if not ok:
        print("         Need 3.10 or newer. On macOS: brew install python@3.12")
    return ok


def check_platform() -> None:
    print(f"{OK} {platform.system()} {platform.release()} on {platform.machine()}")
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        print("         ! Running under Rosetta (x86_64). The Apple GPU will not")
        print("           be used. Reinstall Python natively for arm64.")


def check_packages() -> tuple[bool, bool]:
    core = ["pandas", "numpy", "requests", "matplotlib", "rank_bm25", "rapidfuzz"]
    heavy = ["torch", "transformers", "sentence_transformers"]
    optional = ["bibtexparser", "faiss"]

    core_ok = True
    print("\nCore packages")
    for name in core:
        try:
            m = importlib.import_module(name)
            ver = getattr(m, "__version__", "")
            print(f"{OK} {name} {ver}")
        except ImportError:
            print(f"{BAD} {name} is missing")
            core_ok = False

    heavy_ok = True
    print("\nModel packages (needed for the dense arms and the support check)")
    for name in heavy:
        try:
            m = importlib.import_module(name)
            print(f"{OK} {name} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"{BAD} {name} is missing")
            heavy_ok = False

    print("\nOptional")
    for name in optional:
        try:
            m = importlib.import_module(name)
            print(f"{OK} {name} {getattr(m, '__version__', '')}")
        except ImportError:
            note = ("BibTeX exports cannot be read" if name == "bibtexparser"
                    else "dense search falls back to NumPy, same results")
            print(f"{WARN} {name} not installed - {note}")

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
            if getattr(torch.backends, "mps", None) is not None:
                if not torch.backends.mps.is_built():
                    print("         This PyTorch build has no Metal support.")
                    print("         pip install --upgrade --force-reinstall torch")
        except ImportError:
            pass
    elif dev == "mps":
        # A tiny real computation: is_available() can be true while the first
        # actual operation fails on a broken install.
        try:
            import torch
            x = torch.ones(3, 3, device="mps") @ torch.ones(3, 3, device="mps")
            assert float(x[0][0]) == 3.0
            print(f"{OK} Metal matmul works")
        except Exception as e:                       # noqa: BLE001
            print(f"{BAD} Metal present but a test computation failed: {e}")


def check_project() -> bool:
    print("\nProject files")
    import config

    ok = True
    for label, path in [
        ("topics", config.TOPICS_FILE),
        ("raw exports dir", config.RAW_DIR),
    ]:
        exists = path.exists()
        print(f"{OK if exists else BAD} {label}: {path}")
        ok = ok and exists

    n_raw = len(list(config.RAW_DIR.glob("*.csv"))) + \
        len(list(config.RAW_DIR.glob("*.bib")))
    print(f"{OK if n_raw else WARN} {n_raw} export file(s) in data/raw/")

    for label, path in [
        ("corpus", config.CORPUS_JSONL),
        ("bm25 index", config.INDEX_DIR / "bm25.pkl"),
        ("dense index", config.INDEX_DIR / "dense.npy"),
    ]:
        print(f"{OK if path.exists() else WARN} {label}: "
              f"{'built' if path.exists() else 'not built yet'}")

    print(f"{OK if config.CONTACT_EMAIL else WARN} CONTACT_EMAIL "
          f"{'is set' if config.CONTACT_EMAIL else 'not set in .env (optional)'}")

    if config.OPENALEX_API_KEY:
        print(f"{OK} OPENALEX_API_KEY is set")
    else:
        print(f"{WARN} OPENALEX_API_KEY is not set")
        print("         Copy .env.example to .env and paste a free key from")
        print("         https://help.openalex.org/api/authentication/ ; without one,")
        print("         many citations come back unchecked.")

    return ok


def check_network() -> None:
    print("\nScholarly APIs (needed for --verify live)")
    import requests
    for name, url in [
        ("OpenAlex", "https://api.openalex.org/works?search=attention&per-page=1"),
        ("Crossref", "https://api.crossref.org/works?query.bibliographic=attention&rows=1"),
    ]:
        try:
            r = requests.get(url, timeout=25)
            print(f"{OK if r.status_code == 200 else BAD} {name}: HTTP {r.status_code}")
        except Exception as e:                       # noqa: BLE001
            print(f"{BAD} {name}: {type(e).__name__}")
            print("         Live verification will not work without this.")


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
        if not heavy_ok:
            print("\n(Model packages missing, so only the 'none' and 'bm25'")
            print(" arms will run. Install torch + sentence-transformers for")
            print(" the dense arms and the support check.)")
    else:
        print("Fix the [FAIL] lines above before continuing.")
    print("=" * 62)


if __name__ == "__main__":
    main()
