"""Build the OpenStax excerpt collection and prepare question-only BM25 prompts."""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from importlib import import_module
from pathlib import Path
from urllib.request import urlopen

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "results/experiment_config.json").read_text(encoding="utf-8"))
RAG = CONFIG["plan"]["rag"]
REVISION = RAG["source_revision"]
CACHE = ROOT / "temp" / "openstax" / REVISION
CORPUS = ROOT / "knowledge_base.json"
BASE_PROMPT = CONFIG["phase_2"]["base_prompt"]
RAG_PROMPT = (
    "Answer the medical question based on the image.\n"
    "Use the following medical knowledge only if it is relevant.\n"
    "Do not let unrelated knowledge override the image.\n"
    "Provide a short and direct answer.\n\n"
    "Medical knowledge:\n{retrieved_context}\n\nQuestion: {question}"
)

# One-based positions in the ordinary prose of each pinned CNXML module.
# A range combines neighboring paragraphs into a single passage.
SELECTION = {
    45990: "3 7 8 9 10 11-12 13",
    45991: "3 5-6 8 10 11 12",
    46046: "1 3 7 8 9",
    46048: "1 3 12 20",
    46049: "2 7 19 22 24 26",
    46281: "2 3 4 5 13-14 16",
    46282: "2 4 6",
    46350: "1 2 3-4 5 8",
    46352: "1 4 8-9 10 14 15 16 18 19 23 24",
    46355: "1-2 4 8 11 15 19-20 23 25 33 34 41 42 43 45 48 50",
    46392: "6 24 28 29 30",
    46427: "3 6 7 13",
    46429: "1 2 4 5 8",
    46496: "2 3 5-6 13 14 21",
    46500: "2 4",
    46506: "4 5 13 17-18 19 20 21",
    46511: "25 28",
    46512: "4 5 6 7 9 27 28 29 32",
    46517: "4 5 6",
    46533: "2 4-5 6 7 8 9 12 16 17 19 20 25 26 27 32",
    46548: "1-2 8 13 15 18 19 20 22-23 24 25",
    46549: "1-2 15",
    46551: "1 2 3 5 7 8",
    46553: "8 13 15",
    46563: "6 11 22-23 25 27",
    46597: "1 2 3 17 19-20 29",
    46646: "6 9 13 15 17 18 22 29 30 32 42 43 50",
    46676: "2 4 5 9 14 18 24 27 28 31 32 33 40",
    46699: "2",
    46719: "3 4 5 6 7-8 9-10 12 13 15 16 18",
}

# One-based sentence selections for long paragraphs, tangents and figure references.
# These positions apply only to the specified excerpts in this source revision.
SENTENCES = {
    (45991, 3): [1, 2, 3, 4], (45991, 8): [1, 2, 3],
    (45991, 11): [1, 2, 4], (45991, 12): [1, 3, 4, 5],
    (46282, 6): [1, 2, 3, 4, 5], (46500, 2): [1, 2, 3, 4, 5],
    (46506, 21): [1, 2, 4, 5],
    (46512, 28): [1, 2, 3, 5, 6, 7], (46533, 6): [3, 4, 5, 6, 7, 8],
    (46533, 12): [1, 2, 3, 4, 5, 6], (46551, 5): [3, 4, 5, 6, 7, 8, 9, 10],
    (46597, 29): [1, 2, 3], (46646, 9): [1, 2, 3, 4, 5],
    (46646, 18): [1, 2, 3, 4, 5, 6], (46646, 22): [1, 2, 3, 4, 5, 6],
    (46646, 50): [1, 2, 3, 4, 5, 6], (46676, 2): [1, 3, 4, 5, 6],
    (46676, 14): [1, 2, 3], (46699, 2): [1, 2, 3], (46719, 16): [1, 2, 3],
}


def read_module(number):
    module = f"m{number}"
    path = CACHE / f"{module}.cnxml"
    if not path.exists():
        url = (f"https://raw.githubusercontent.com/openstax/osbooks-anatomy-physiology/"
               f"{REVISION}/modules/{module}/index.cnxml")
        with urlopen(url, timeout=40) as response:
            raw = response.read()
        ET.fromstring(raw)  # Reject a failed download before caching.
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    root = ET.parse(path).getroot()
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
        if node.tag == "link" and not node.text and not len(node):
            node.text = "@"  # An empty internal reference, often a figure number.
    if root.findtext("metadata/content-id") != module:
        raise ValueError(f"Unexpected module in {path}")
    return root


def plain_text(node):
    return " ".join("".join(node.itertext()).split())


def paragraphs(parent, heading):
    """Skip special sections, cases, exercises, figures, notes and tables."""
    for child in parent:
        if child.tag == "para":
            yield heading, child
        elif child.tag == "section" and "class" not in child.attrib:
            title = child.find("title")
            yield from paragraphs(child, plain_text(title) if title is not None else heading)


def excerpt(number, start, nodes):
    text = " ".join(plain_text(node) for node in nodes)
    text = re.sub(r"\s*\((?:see )?@[^()]*\)", "", text)
    keep = SENTENCES.get((number, start))
    if keep:
        sentences = re.split(r"(?<=\.) ", text)
        text = " ".join(sentences[i - 1] for i in keep)
    text = re.sub(r",? as (?:illustrated|seen) in @", "", text)
    text = re.sub(r"As (?:you can see|shown) in @, the ", "The ", text)
    if "@" in text or not text:
        raise ValueError(f"Review references in module {number}, paragraph {start}")
    return text


def record(number, key, title, text, ids):
    return {
        "document_id": f"m{number}-{key}",
        "title": title,
        "text": text,
        "source_url": f"{RAG['source_repository']}/blob/{REVISION}/modules/m{number}/index.cnxml",
        "source_ids": ids,
        "attribution": "J. Gordon Betts et al., Anatomy and Physiology 2e, OpenStax, Rice University",
        "license": "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
        "changes": "Selected excerpts, grouped and reformatted with cross-references omitted.",
    }


def build_documents():
    documents = []
    for number, selection in SELECTION.items():
        root = read_module(number)
        title = plain_text(root.find("title"))
        rows = list(paragraphs(root.find("content"), title))
        for span in selection.split():
            bounds = [int(i) for i in span.split("-")]
            first, last = bounds[0], bounds[-1]
            nodes = [node for _, node in rows[first - 1:last]]
            heading = rows[last - 1][0]
            label = f"{title} — {heading}" if heading != title else title
            documents.append(record(number, f"p{first:03}", label, excerpt(number, first, nodes),
                                    [node.attrib["id"] for node in nodes]))

        # The textbook defines directions and body planes in lists, outside paragraphs.
        if number == 45990:
            for list_id, first, last, heading in [
                ("fs-id1898112", 1, 4, "Directional Terms"),
                ("fs-id1898112", 5, 10, "Directional Terms"),
                ("fs-id2025531", 1, 3, "Body Planes"),
            ]:
                items = root.find(f".//list[@id='{list_id}']").findall("item")
                text = " ".join(plain_text(item) for item in items[first - 1:last])
                doc = record(number, f"{list_id}-{first}", f"{title} — {heading}", text, [list_id])
                doc["list_items_inclusive"] = [first, last]
                documents.append(doc)
    for field in ("document_id", "text"):
        if len({doc[field] for doc in documents}) != len(documents):
            raise ValueError(f"Duplicate {field}")
    return documents


def verify_corpus(raw):
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    expected = CONFIG.get("phase_4", {}).get("knowledge_base_sha256")
    if expected and digest != expected:
        raise ValueError("Corpus differs from the frozen Phase 4 collection")
    return digest


def build_corpus():
    documents = build_documents()
    raw = (json.dumps(documents, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    digest = verify_corpus(raw)
    CORPUS.write_bytes(raw)
    sizes = [len(doc["text"].split()) for doc in documents]
    print(f"{len(sizes)} passages, {sum(sizes) / len(sizes):.2f} words on average")
    print(f"SHA-256 {digest}")


# Apply the same small English function-word and question boilerplate list on both sides.
STOP_WORDS = frozenset("""
    a an and any are as at be been being by can could did do does for from had has have
    here how if in into is it its may of on or should than that the their them there
    these they this those to was were what when where which who why will with would you
    appear appears based describe depicted form forms identify image images indicate
    like look looks picture pictured present see seen show showing shown shows visible
""".split())


def tokenize(text):
    return [word for word in re.findall(r"[a-z]+", text.lower()) if word not in STOP_WORDS]


def context_text(hits):
    return "\n\n".join(hit["text"] for hit in hits)


class MedicalRetriever:
    """Build once and reuse for all questions. Only passage text enters the index."""

    def __init__(self):
        raw = CORPUS.read_bytes()
        verify_corpus(raw)
        self.documents = json.loads(raw)
        corpus = [tokenize(doc["text"]) for doc in self.documents]
        self.index = BM25Okapi(corpus, k1=RAG["k1"], b=RAG["b"], epsilon=RAG["epsilon"])

    def retrieve(self, question, tokenizer):
        query = tokenize(question)
        if not query:
            return []
        scores = self.index.get_scores(query)
        # With BM25Okapi a positive score requires at least one indexed term match.
        matches = [i for i, score in enumerate(scores) if score > 0]
        matches.sort(key=lambda i: (-scores[i], self.documents[i]["document_id"]))
        hits = []
        for i in matches[:RAG["top_k"]]:
            doc = self.documents[i]
            hit = {key: doc[key] for key in ("document_id", "title", "text", "source_url")}
            hit["score"] = float(scores[i])
            context = context_text(hits + [hit])
            if len(tokenizer.encode(context, add_special_tokens=False)) > RAG["max_context_tokens"]:
                break  # Keep a ranked prefix of whole passages.
            hits.append(hit)
        return hits

    def augment(self, question, tokenizer):
        """Return the model input and exactly the passages to log with the prediction."""
        hits = self.retrieve(question, tokenizer)
        if not hits:
            return BASE_PROMPT.format(question=question), []
        prompt = RAG_PROMPT.format(retrieved_context=context_text(hits), question=question)
        return prompt, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true", help="Build the pinned OpenStax collection")
    action.add_argument("--query", help="Inspect a standalone question without loading model weights")
    args = parser.parse_args()
    if args.build:
        build_corpus()
    else:
        processor = import_module("02_finetune").load_processor()
        prompt, hits = MedicalRetriever().augment(args.query, processor.tokenizer)
        print(json.dumps({"prompt": prompt, "hits": hits}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
