"""Original multilingual registry tasks with simulator-style verified labels."""
from dataclasses import dataclass
from hashlib import blake2s
from random import Random
import re

SPLIT_START = {"train": 0, "validation": 10**9, "test": 2*10**9}
SPLIT_SIZE = 10**9
VOCAB = 512
ANSWERS = ("luma", "neri", "tavo", "zefi", "unknown")
KEYS = ("kavi", "mepa", "risa", "sotu")
LANGUAGES = {
    "en": ("reports", "correction", "lookup", "ledger", "entries", "currently"),
    "es": ("informa", "corrección", "consulta", "registro", "entradas", "vigente"),
    "fr": ("annonce", "correction", "recherche", "registre", "entrées", "actuel"),
    "de": ("meldet", "korrektur", "abfrage", "register", "einträge", "gültig"),
    "it": ("segnala", "correzione", "ricerca", "registro", "voci", "attuale"),
    "pt": ("informa", "correção", "consulta", "registo", "entradas", "atual"),
}
GENERATOR = "polytext-registry-v1"
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def token_id(word):
    return 1 + int.from_bytes(blake2s(word.encode("utf-8"), digest_size=4).digest(), "little") % (VOCAB-1)


@dataclass(frozen=True)
class TextTask:
    seed: int
    split: str
    language: str
    genre: str
    group: str
    template: tuple[str, ...]
    query: str
    records: tuple[tuple[str, int], ...]
    answer: int
    text: str
    tokens: tuple[int, ...]


def sample(seed, split, language="en", length=64, genre="ledger"):
    start = SPLIT_START[split]
    if not start <= seed < start + SPLIT_SIZE:
        raise ValueError("seed is outside its split")
    if length < 16 or length > 8192 or genre not in {"ledger", "dialogue"}:
        raise ValueError("expected 16–8192 tokens and an available genre")
    rng = Random(seed)
    report, correction, lookup, title, entries, current = LANGUAGES[language]
    query = rng.choice(KEYS)
    missing = seed % 5 == 0
    count = min(128, (length-8)//4)
    distractors = [key for key in KEYS if key != query]
    records = [(rng.choice(distractors), rng.randrange(4)) for _ in range(count)]
    if not missing:
        latest = rng.randrange(count//2 + 1, count) if count > 2 else count-1
        records[latest] = (query, rng.randrange(4))
        if count > 4:
            old = (records[latest][1] + rng.randrange(1, 4)) % 4
            records[count//2] = (query, old)
    answer = next((value for key, value in reversed(records) if key == query), 4)
    words = []
    if split == "train":
        template = ("train-prefix", "train-query")
        for i, (key, value) in enumerate(records):
            speaker = correction if i % 3 == 2 else report
            words.extend([speaker if genre == "dialogue" else title, key, "=", ANSWERS[value]])
        prompt = [lookup, query, "?"]
    else:
        # The exact surface forms are held out. Symbols deliberately remain shared.
        template = (split + "-suffix", split + "-query")
        symbol = ":" if split == "test" else "/"
        for key, value in records:
            words.extend([key, symbol, ANSWERS[value], current if genre == "dialogue" else entries])
        prompt = ["?", query, current]
    # Distractors precede the actual observations and query.
    fillers = [title, report, entries, correction]
    words = [rng.choice(fillers) for _ in range(length-len(words)-len(prompt))] + words + prompt
    text = " ".join(words)
    return TextTask(seed, split, language, genre, f"{GENERATOR}:{seed}:{length}", template,
                    query, tuple(records), answer, text, tuple(token_id(w) for w in TOKEN.findall(text)))


def batch(items):
    import torch
    lengths = torch.tensor([len(item.tokens) for item in items], dtype=torch.long)
    data = torch.zeros((len(items), int(lengths.max())), dtype=torch.long)
    for row, item in enumerate(items):
        data[row, :lengths[row]] = torch.tensor(item.tokens, dtype=torch.long)
    return data, lengths, torch.tensor([item.answer for item in items], dtype=torch.long)

