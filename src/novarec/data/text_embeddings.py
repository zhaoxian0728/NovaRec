"""Item text vectors from a small language model (version 2, step 3a).

Plain-words summary
-------------------
* TF-IDF (features.py) compares words, so "rucksack" and "backpack" look unrelated. A language model
  gives numbers that describe the meaning, so these two should be close together.
* word piece = the small parts of words the model reads. Longer texts are cut off at a fixed number.
* The model is used as it is and never trained on our data. So, unlike TF-IDF, one table of vectors
  is valid for every cutoff.
* Do not use a model trained on Amazon Reviews 2023 (such as BLaIR): it may have seen our answers.

The text is features.item_text: title, features, description. Never ratings, review text or category
names. Row i is the product with number i in artifacts/features/item_index.json.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import item_text, l2_normalize

DIMS = 384
VECTORS_FILE, INFO_FILE = "text_embeddings.npy", "text_embeddings.json"


@dataclass
class TextModel:
    encode: Callable[[list[str]], np.ndarray]             # texts -> [n_texts, DIMS]
    count_pieces: Callable[[list[str]], np.ndarray]       # texts -> word pieces of each full text
    revision: str | None = None                           # version (commit hash), if known


def stop(message: str) -> SystemExit:
    return SystemExit(f"STOP: {message}")


# ---------------------------------------------------------------------- texts -> vectors
def product_texts(items: pd.DataFrame, item_index: dict) -> tuple[list[str], list[str]]:
    """(product ids, their texts) in the order of item_index.json. Stops if the products differ."""
    ids = list(item_index)
    if list(item_index.values()) != list(range(len(ids))):
        raise stop("the row numbers in item_index.json do not run from 0 upwards in order.")
    # the same rows and order as features.build_item_features
    df = items[items["has_meta"].astype(bool)].sort_values("item_id")
    have = df["item_id"].tolist()
    if have != ids:
        missing, extra = sorted(set(ids) - set(have)), sorted(set(have) - set(ids))
        raise stop("items.parquet and item_index.json do not hold the same products in the same "
                   f"order. Only in item_index.json: {len(missing)} {missing[:3]}. Only in "
                   f"items.parquet: {len(extra)} {extra[:3]}. (No difference listed: the order or a "
                   f"repeated product is the problem.)")
    return ids, [item_text(r) for _, r in df.iterrows()]


def check_vectors(vectors: np.ndarray, texts: list[str]) -> None:
    """Stop unless the table is float32 [products, DIMS] with zeros only where the text is empty."""
    if vectors.shape != (len(texts), DIMS) or vectors.dtype != np.float32:
        raise stop(f"the text vectors are {vectors.dtype} {vectors.shape}, expected float32 "
                   f"{(len(texts), DIMS)}.")
    if not np.isfinite(vectors).all():
        raise stop("the text vectors hold NaN or infinite values.")
    has_text = np.array([t != "" for t in texts], dtype=bool)
    if not np.array_equal(vectors.any(axis=1), has_text):
        raise stop("a product with text has a vector of zeros, or one without text has numbers.")


def embed_products(texts: list[str], encode: Callable[[list[str]], np.ndarray]) -> np.ndarray:
    """float32 [products, DIMS], rows of length 1. An empty text is not sent to the model: zeros."""
    out = np.zeros((len(texts), DIMS), dtype=np.float32)
    rows = [j for j, t in enumerate(texts) if t]
    if rows:
        raw = np.asarray(encode([texts[j] for j in rows]), dtype=np.float32)
        if raw.shape != (len(rows), DIMS):
            raise stop(f"the language model returned a table of {raw.shape}, expected "
                       f"{(len(rows), DIMS)}.")
        if not np.isfinite(raw).all():
            raise stop("the language model returned NaN or infinite values.")
        out[rows] = l2_normalize(raw)
    check_vectors(out, texts)
    return out


# ---------------------------------------------------------------------- the real model
def check_ready(device: str = "cuda") -> None:
    """Stop early, with a clear message, if the real model cannot run here."""
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise stop("no GPU found, and there are no saved text vectors yet. On Colab: Runtime -> "
                   "Change runtime type -> T4 GPU. Nothing was saved.")
    if importlib.util.find_spec("sentence_transformers") is None:
        raise stop("the package sentence-transformers is not installed. Run: "
                   "pip install sentence-transformers")


def load_text_model(text_model: str, max_word_pieces: int, batch_size: int,
                    device: str = "cuda") -> TextModel:
    check_ready(device)
    from huggingface_hub import try_to_load_from_cache
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(text_model, device=device)
    model.max_seq_length = max_word_pieces

    def encode(texts):
        return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=True)

    def count_pieces(texts):
        """Full length, with the special start and end marks that count towards the limit."""
        out = []
        for s in range(0, len(texts), 1000):
            enc = model.tokenizer(texts[s:s + 1000], truncation=False, padding=False, verbose=False)
            out += [len(x) for x in enc["input_ids"]]
        return np.array(out, dtype=np.int64)

    # Downloaded files are kept in a folder named after the commit: .../snapshots/<hash>/config.json
    path = try_to_load_from_cache(text_model, "config.json")
    return TextModel(encode, count_pieces, Path(path).parent.name if isinstance(path, str) else None)


# ---------------------------------------------------------------------- save and use again
def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def text_hash(ids: list[str], texts: list[str]) -> str:
    h = hashlib.sha256()
    for pair in zip(ids, texts, strict=True):
        h.update(json.dumps(pair).encode() + b"\n")
    return h.hexdigest()


def both_saved(folder: Path) -> bool:
    """True if both files are there, False if none is. Only one: stop, never delete it here."""
    paths = [folder / VECTORS_FILE, folder / INFO_FILE]
    there = [p for p in paths if p.exists()]
    if len(there) == 1:
        other = next(p for p in paths if p not in there)
        raise stop(f"{there[0]} exists, but {other.name} is missing, so an earlier run was cut off "
                   f"while saving. To fix it, delete this one file by hand: {there[0].name} in "
                   f"{folder.as_posix()}/. Then run the step again. The script never deletes it "
                   f"itself.")
    return len(there) == 2


def load_saved(folder: Path, expected: dict, texts: list[str]) -> tuple[np.ndarray, dict]:
    """The saved vectors, if they were made from exactly these texts with exactly these settings."""
    path, info_path = folder / VECTORS_FILE, folder / INFO_FILE
    advice = (f"Nothing was changed. Undo the change, or, if you really want new vectors, move both "
              f"files out of {folder.as_posix()}/ by hand.")
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        wrong = [f"{key}: saved {info.get(key)!r}, now {value!r}" for key, value in expected.items()
                 if info.get(key) != value]
    except (OSError, ValueError, AttributeError) as e:
        raise stop(f"{info_path} is unreadable ({e}). {advice}") from e
    if wrong:
        raise stop(f"the saved text vectors do not match this run: {'; '.join(wrong)}. {advice}")
    if file_hash(path) != info.get("vectors_sha256"):
        raise stop(f"{path} is damaged or was changed after it was saved. {advice}")
    vectors = np.load(path)
    check_vectors(vectors, texts)
    return vectors, info


def save_new(folder: Path, vectors: np.ndarray, info: dict) -> dict:
    """Write both files under a temporary name and rename them at the end. Never overwrites."""
    folder.mkdir(parents=True, exist_ok=True)
    path, info_path = folder / VECTORS_FILE, folder / INFO_FILE
    tmp, info_tmp = (p.with_name(p.name + ".tmp") for p in (path, info_path))
    with open(tmp, "wb") as f:
        np.save(f, vectors)
    info = {**info, "vectors_sha256": file_hash(tmp)}
    info_tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    if path.exists() or info_path.exists():
        raise stop(f"{folder} already holds text vectors. They are never overwritten.")
    tmp.rename(path)
    info_tmp.rename(info_path)
    return info


def saved_or_new(folder: str | Path, ids: list[str], texts: list[str], settings: dict,
                 load_model: Callable[..., TextModel] = load_text_model
                 ) -> tuple[np.ndarray, dict, bool]:
    """(vectors, information, True if they were saved before).

    settings: text_model, max_word_pieces, batch_size. load_model is only called if nothing is saved.
    The model version is stored but not compared later: that would need the model or the internet.
    """
    folder = Path(folder)
    expected = {**settings, "n_products": len(ids), "dims": DIMS, "texts_sha256": text_hash(ids, texts)}
    if both_saved(folder):
        return *load_saved(folder, expected, texts), True
    model = load_model(**settings)
    filled = [t for t in texts if t]
    pieces = np.asarray(model.count_pieces(filled))
    vectors = embed_products(texts, model.encode)
    info = {**expected, "model_version": model.revision, "n_empty_text": len(texts) - len(filled),
            "n_cut_off": int((pieces > settings["max_word_pieces"]).sum())}
    return vectors, save_new(folder, vectors, info), False
