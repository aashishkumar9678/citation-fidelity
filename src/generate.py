"""
Step 4: ask the model to write a related-work passage with citations.

The important design decision lives in this file.

Both prompts -- with retrieval and without -- demand the SAME output shape:

    a passage whose sentences end in [1], [2], ...
    then a line "REFERENCES:"
    then one numbered reference per line

If the baseline produced free-form prose citations while the RAG arms produced
numbered ones, the parser would behave differently on each and we would be
measuring a formatting difference as if it were a hallucination difference.
Identical format across arms is what makes the comparison honest.

Backends:
    hf      transformers running locally         (the real one)
    mock    deterministic fake output            (for testing the plumbing)

    python src/generate.py --topic "graph neural networks" --arm none --backend mock
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.device import pick_device  # noqa: E402


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are helping write the related-work section of a computer science "
    "paper. Write in the formal register of an academic literature review."
)

# Used by bm25 / dense / dense_rerank. The model is given real papers and told
# to cite only those. "Only" is doing a lot of work: without it the model mixes
# retrieved papers with remembered ones and the arm stops being clean.
RAG_TEMPLATE = """\
Write a related-work paragraph about: {topic}

Use ONLY the papers listed below. Cite them by their number in square \
brackets at the end of the sentence that uses them, like this [1] or [2,5]. \
Do not cite any paper that is not in this list. Do not invent papers.

AVAILABLE PAPERS:
{papers}

{format_rules}"""

# Used by the 'none' arm. No papers are supplied, so whatever the model cites
# comes entirely from memory -- which is exactly the failure mode we are
# measuring. The output format is identical to the RAG prompt.
BASELINE_TEMPLATE = """\
Write a related-work paragraph about: {topic}

Cite real published papers from the research literature. Put a citation \
marker in square brackets at the end of each sentence that uses a paper, \
like this [1] or [2,5]. Number the papers from [1].

{format_rules}"""

# Shared word for word by both prompts, so the output format cannot differ
# between arms. The layout is shown, not just described: a 1.5B model given
# only the description wrote no reference list at all.
FORMAT_RULES = """\
Write {n_citations} to {n_citations_max} sentences. Then write the line \
REFERENCES: and list every paper you cited, one per line. Your answer must \
have exactly this layout:

<your paragraph, with citation markers such as [1] and [2]>

REFERENCES:
[1] Authors. Title. Venue, Year.
[2] Authors. Title. Venue, Year.

Begin now.
"""


def format_papers(papers: list[dict]) -> str:
    """
    Render retrieved papers for the prompt.

    Abstracts are truncated to roughly 60 words. The model needs enough to tell
    what the paper is about, but 10 full abstracts would crowd out the
    instructions in a small model's context window.
    """
    lines = []
    for i, p in enumerate(papers, start=1):
        words = p["abstract"].split()
        snippet = " ".join(words[:60]) + ("..." if len(words) > 60 else "")
        authors = (p.get("authors") or "Unknown").split(";")[0].strip()
        lines.append(
            f"[{i}] {authors}. {p['title']}. "
            f"{p.get('venue', 'n/a')}, {p.get('year', 'n/a')}.\n"
            f"    {snippet}"
        )
    return "\n\n".join(lines)


def build_prompt(topic: str, papers: list[dict]) -> str:
    """Pick the prompt by whether papers were supplied, not by arm name."""
    template = BASELINE_TEMPLATE if not papers else RAG_TEMPLATE
    rules = FORMAT_RULES.format(
        n_citations=config.CITATIONS_REQUESTED,
        n_citations_max=config.CITATIONS_REQUESTED + 2,
    )
    return template.format(
        topic=topic,
        papers=format_papers(papers) if papers else "",
        format_rules=rules,
    )


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class HFGenerator:
    """
    A local instruct model through transformers.

    Greedy decoding (do_sample=False) plus a fixed seed means the same prompt
    always gives the same passage. That is non-negotiable here: if the output
    changed between runs we could not tell a retrieval effect from noise.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model_name or config.GENERATOR_MODEL
        self.device = device or pick_device()

        print(f"Loading {self.model_name} on {self.device} "
              f"(first run downloads the weights)...")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # float16 halves memory and roughly doubles speed on the M2 GPU.
        # CPU keeps float32: half precision on CPU is slower, not faster.
        dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32

        # transformers renamed torch_dtype -> dtype. Try the new name, fall
        # back to the old one, so the project runs on either version.
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, dtype=dtype)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=dtype)

        self.model.to(self.device)
        self.model.eval()
        print(f"  loaded ({sum(p.numel() for p in self.model.parameters()) / 1e9:.1f}B "
              f"parameters)")

    def generate(self, prompt: str, seed: int) -> str:
        from transformers import set_seed
        set_seed(seed)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=False,              # greedy == reproducible
                temperature=None,             # must be None when not sampling
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        # Slice off the prompt tokens so we return only what the model wrote.
        return self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()


class MockGenerator:
    """
    Fake output for testing the pipeline without a GPU or model download.

    It deliberately produces BOTH kinds of reference:
      - with retrieval: real titles taken from the supplied papers
      - without       : plausible invented titles
    so parse_citations.py and verify.py can be exercised on realistic input.
    """

    def generate_with_papers(self, topic: str, papers: list[dict], seed: int) -> str:
        rng = random.Random(seed)
        n = min(len(papers), config.CITATIONS_REQUESTED)
        chosen = papers[:n]

        sentences, refs = [], []
        for i, p in enumerate(chosen, start=1):
            sentences.append(
                f"Prior work has examined {topic} from several angles [{i}]."
            )
            authors = (p.get("authors") or "Unknown").split(";")[0].strip()
            refs.append(f"[{i}] {authors}. {p['title']}. "
                        f"{p.get('venue', 'n/a')}, {p.get('year', 'n/a')}.")

        # One deliberately mis-attributed citation: a real paper attached to a
        # claim it does not make. This is the failure mode retrieval does NOT
        # fix, and the analysis needs examples of it.
        if len(chosen) >= 2 and rng.random() < 0.3:
            sentences.append(
                f"One study reports that {topic} reduces training cost "
                f"by an order of magnitude [2]."
            )

        return "\n".join(sentences) + "\n\nREFERENCES:\n" + "\n".join(refs)

    def generate_baseline(self, topic: str, seed: int) -> str:
        rng = random.Random(seed)
        stems = ["A Survey of", "Rethinking", "Towards Robust", "On the Limits of",
                 "Efficient", "Scaling"]
        surnames = ["Chen", "Kumar", "Silva", "Novak", "Okafor", "Tanaka"]

        sentences, refs = [], []
        for i in range(1, config.CITATIONS_REQUESTED + 1):
            sentences.append(f"Earlier research addressed {topic} [{i}].")
            refs.append(
                f"[{i}] {rng.choice(surnames)} et al. "
                f"{rng.choice(stems)} {topic.title()}. "
                f"Proceedings of the International Conference, "
                f"{rng.randint(2016, 2024)}."
            )
        return "\n".join(sentences) + "\n\nREFERENCES:\n" + "\n".join(refs)

    def generate(self, prompt: str, seed: int) -> str:   # pragma: no cover
        raise NotImplementedError("MockGenerator is driven by run_study.py")


# ---------------------------------------------------------------------------

def generate_passage(topic: str, papers: list[dict], backend, seed: int) -> str:
    """
    One passage for one topic under one arm.

    The seed is derived per topic by the caller, so topic 7 gets the same seed
    in every arm. That removes generation randomness as an explanation for any
    difference between arms.
    """
    if isinstance(backend, MockGenerator):
        return (backend.generate_with_papers(topic, papers, seed) if papers
                else backend.generate_baseline(topic, seed))
    return backend.generate(build_prompt(topic, papers), seed)


def get_backend(name: str, model_name: str | None = None):
    if name == "mock":
        return MockGenerator()
    if name == "hf":
        return HFGenerator(model_name)
    raise ValueError(f"Unknown backend: {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topic", required=True)
    ap.add_argument("--arm", default="none", choices=config.ARMS)
    ap.add_argument("--backend", default="mock", choices=["mock", "hf"])
    args = ap.parse_args()

    papers = []
    if args.arm != "none":
        from src.retrieval import Retriever
        r = Retriever(load_dense=args.arm.startswith("dense"),
                      load_reranker=(args.arm == "dense_rerank"))
        papers = r.retrieve(args.topic, arm=args.arm)
        print(f"Retrieved {len(papers)} papers\n")

    backend = get_backend(args.backend)
    print(generate_passage(args.topic, papers, backend, config.SEED))


if __name__ == "__main__":
    main()
