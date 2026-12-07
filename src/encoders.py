"""Text encoders (CPU-friendly), with on-disk caching.

XLLexeme re-implements the tokenisation and pooling of the WordTransformer package
(github.com/pierluigic/xl-lexeme) on top of plain `transformers`, because the original
package depends on `distutils`, which no longer exists in Python 3.12+:

  - the target span is wrapped in the added tokens <t> ... </t>;
  - the token sequence is centred on the target and truncated to max_seq_length (128);
  - the sentence embedding is the attention-masked mean over all tokens.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

CACHE = Path(__file__).resolve().parent.parent / "outputs" / "cache"


def _cache_path(tag: str, keys: list[str]) -> Path:
    h = hashlib.sha1("\n".join(keys).encode()).hexdigest()[:16]
    return CACHE / f"{tag}-{h}.npy"


def cached(tag: str, keys: list[str], fn) -> np.ndarray:
    """Compute fn() once per (tag, keys) and store it as .npy."""
    path = _cache_path(tag, keys)
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


class XLLexeme:
    name = "pierluigic/xl-lexeme"

    def __init__(self, max_seq_length: int = 128, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModel.from_pretrained(self.name).eval()
        self.max_len = max_seq_length

    def _tokens(self, text: str, start: int, end: int) -> list[int]:
        t = self.tok
        left, target, right = text[:start], text[start:end], text[end:]
        toks: list[str] = t.tokenize(left) if left else []
        p0 = len(toks)
        toks += t.tokenize("<t>") + t.tokenize(target) + t.tokenize("</t>")
        p1 = len(toks)
        toks += t.tokenize(right) if right else []
        if len(toks) + 2 > self.max_len:
            toks = self._center(toks, (p0, p1), self.max_len - 2)
        return t.convert_tokens_to_ids([t.cls_token, *toks, t.sep_token])

    @staticmethod
    def _center(ids: list, pos: tuple[int, int], max_len: int) -> list:
        # identical to WordTransformer.center_sentence
        left, mid, right = ids[: pos[0]], ids[pos[0] : pos[1]], ids[pos[1] :]
        ol = len(left) - int((max_len - len(mid)) / 2)
        or_ = len(right) - int((max_len - len(mid)) / 2)
        if ol > 0 and or_ > 0:
            left, right = left[ol:], right[: len(right) - or_]
        elif ol > 0 >= or_:
            left = left[ol:]
        else:
            right = right[: len(right) - or_]
        return left + mid + right

    @torch.no_grad()
    def encode(self, items: list[tuple[str, int, int]], batch_size: int = 32) -> np.ndarray:
        """items: (text, start, end) -> L2-normalised embeddings, shape (n, 1024)."""
        ids = [self._tokens(*it) for it in items]
        order = np.argsort([-len(x) for x in ids])
        out = np.zeros((len(ids), self.model.config.hidden_size), dtype=np.float32)
        pad = self.tok.pad_token_id
        for b in range(0, len(ids), batch_size):
            idx = order[b : b + batch_size]
            m = max(len(ids[i]) for i in idx)
            inp = torch.tensor([ids[i] + [pad] * (m - len(ids[i])) for i in idx])
            att = torch.tensor([[1] * len(ids[i]) + [0] * (m - len(ids[i])) for i in idx])
            h = self.model(input_ids=inp, attention_mask=att).last_hidden_state
            emb = (h * att[..., None]).sum(1) / att.sum(1, keepdim=True)
            out[idx] = torch.nn.functional.normalize(emb, dim=-1).numpy()
        return out


class NLI:
    """Zero-shot entailment scorer (multilingual mDeBERTa-v3 fine-tuned on NLI)."""

    name = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

    def __init__(self, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.name).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent = labels["entailment"]

    @torch.no_grad()
    def entailment(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        """P(entailment | premise, hypothesis), softmax over all NLI classes."""
        order = np.argsort([-len(p) - len(h) for p, h in pairs])
        out = np.zeros(len(pairs), dtype=np.float32)
        for b in range(0, len(pairs), batch_size):
            idx = order[b : b + batch_size]
            enc = self.tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx],
                           truncation="only_first", max_length=256, padding=True, return_tensors="pt")
            probs = self.model(**enc).logits.softmax(-1)[:, self.ent]
            out[idx] = probs.numpy()
        return out


class SentEmb:
    """Retrieval embedder (sentence-transformers) for usage -> definition matching.

    The query is the usage with the target word made explicit; the document is
    "word: definition". `instruct` is prepended to queries for instruction-tuned models
    (multilingual-e5-*-instruct format)."""

    MODELS = {
        "e5": ("intfloat/multilingual-e5-large-instruct",
               "Instruct: Given a sentence and a target word in it, retrieve the dictionary "
               "definition of the meaning the target word has in that sentence\nQuery: "),
        "bge": ("BAAI/bge-m3", ""),
    }

    def __init__(self, key: str):
        from sentence_transformers import SentenceTransformer

        self.name, self.instruct = self.MODELS[key]
        self.model = SentenceTransformer(self.name, device="cpu")
        self.model.max_seq_length = 256

    @staticmethod
    def query_text(text: str, target: str) -> str:
        return f'Word: {target}\nSentence: {text}'

    @staticmethod
    def doc_text(word: str, definition: str) -> str:
        return f"Word: {word}\nDefinition: {definition}"

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.instruct + t for t in texts], batch_size=16,
                                 normalize_embeddings=True, convert_to_numpy=True)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)


class LLMJudge:
    """Open instruction-tuned LLM used as a zero-shot yes/no judge.

    Score = P(Yes) / (P(Yes) + P(No)) for the first answer token; no generation.
    Qwen3 is used in non-thinking mode (enable_thinking=False)."""

    PROMPT = (
        "You are a lexicographer. Decide whether a word in a sentence is used with a given meaning.\n\n"
        "Language: {lang}\nSentence: {text}\nTarget word: {target}\nMeaning: {definition}\n\n"
        "Is the target word used with this meaning in the sentence? Answer only Yes or No."
    )
    LANGS = {"SV": "Swedish", "EN": "English", "IT": "Italian", "ES": "Spanish", "NL": "Dutch", "RU": "Russian"}

    def __init__(self, name: str = "Qwen/Qwen3-1.7B", threads: int | None = None):
        from transformers import AutoModelForCausalLM

        if threads:
            torch.set_num_threads(threads)
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]

    def prompt(self, text: str, target: str, definition: str, lang: str) -> str:
        msg = self.PROMPT.format(lang=self.LANGS.get(lang, lang), text=text, target=target, definition=definition)
        return self.tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    @torch.no_grad()
    def score(self, prompts: list[str], batch_size: int = 8, progress: bool = True) -> np.ndarray:
        order = np.argsort([-len(p) for p in prompts])
        out = np.zeros(len(prompts), dtype=np.float32)
        for n, b in enumerate(range(0, len(prompts), batch_size)):
            idx = order[b : b + batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True)
            logits = self.model(**enc).logits[:, -1, :]
            two = torch.stack([logits[:, self.yes], logits[:, self.no]], -1).softmax(-1)
            out[idx] = two[:, 0].numpy()
            if progress and n % 25 == 0:
                print(f"  llm {b}/{len(prompts)}", flush=True)
        return out
