"""Toy-data tests for novarec.data.text_embeddings (fake language model, CPU, no internet)."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from novarec.data import text_embeddings as te
from novarec.data.features import item_text

SETTINGS = {"text_model": "fake/model", "max_word_pieces": 4, "batch_size": 8}


def word_vector(word):
    seed = int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "little")
    return np.random.default_rng(seed).normal(size=te.DIMS)


class FakeModel:
    """Stands in for load_text_model: a text is the sum of its word vectors. Remembers every call."""

    def __init__(self, change=lambda table: table):
        self.loads, self.texts, self.change = [], [], change

    def __call__(self, **settings):
        self.loads.append(settings)
        return te.TextModel(self.encode, lambda t: np.array([len(x.split()) for x in t]), "abc123")

    def encode(self, texts):
        self.texts += texts
        return self.change(np.array([sum(map(word_vector, t.split())) for t in texts]))


def never(**settings):
    raise AssertionError("the language model must not be loaded")


def toy_items():
    rows = [("b2", "blue tent", "two person", "for camping in the rain", True),
            ("a1", "red shoes", "", None, True), ("c3", "", None, "", True),
            ("d4", None, float("nan"), "only a description", True), ("x9", "", "", "", False)]
    return pd.DataFrame(rows, columns=["item_id", "title", "features", "description", "has_meta"]
                        ).assign(average_rating=4.5, rating_number=10, review_text="great",
                                 categories=[["Sports", "Zeppelins"]] * 5)


INDEX = {"a1": 0, "b2": 1, "c3": 2, "d4": 3}


# ---------------------------------------------------------------------- texts
def test_texts_follow_item_index_also_when_items_is_shuffled():
    items = toy_items()
    rows = items.set_index("item_id")
    want = [item_text(rows.loc[i]) for i in INDEX]
    assert want == ["red shoes", "blue tent two person for camping in the rain", "",
                    "only a description"]
    for seed in range(5):
        ids, texts = te.product_texts(items.sample(frac=1, random_state=seed), INDEX)
        assert ids == list(INDEX) and texts == want


@pytest.mark.parametrize("index", [
    {"a1": 0, "b2": 1, "c3": 2},                                   # d4 is not in the index
    {**INDEX, "e5": 4},                                            # e5 is not in the items
    {"a1": 0, "b2": 1, "c3": 2, "dX": 3},                          # another product
    {**INDEX, "x9": 4},                                            # a product without metadata
    {"b2": 0, "a1": 1, "c3": 2, "d4": 3},                          # another order
    {"a1": 1, "b2": 0, "c3": 2, "d4": 3},                          # numbers do not follow the rows
    {"a1": 0, "b2": 1, "c3": 2, "d4": 4}])
def test_wrong_products_or_order_stop(index):
    with pytest.raises(SystemExit, match="STOP.*item_index.json"):
        te.product_texts(toy_items(), index)


def test_a_repeated_product_stops():
    items = toy_items()
    with pytest.raises(SystemExit, match="same products"):
        te.product_texts(pd.concat([items, items.iloc[:1]]), INDEX)


def test_ratings_reviews_and_categories_change_nothing():
    a = toy_items()
    b = a.assign(average_rating=1.0, rating_number=0, review_text="awful", categories=[["X"]] * 5)
    assert te.product_texts(a, INDEX) == te.product_texts(b, INDEX)
    assert te.product_texts(a, INDEX) == te.product_texts(
        a[["item_id", "title", "features", "description", "has_meta"]], INDEX)


# ---------------------------------------------------------------------- vectors
def test_rows_have_length_1_and_empty_text_gives_zeros():
    fake = FakeModel(lambda t: t * 7)
    texts = te.product_texts(toy_items(), INDEX)[1]
    v = te.embed_products(texts, fake.encode)
    assert v.shape == (4, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), [1, 1, 0, 1], atol=1e-6) and not v[2].any()
    assert fake.texts == [t for t in texts if t]                   # the full texts, unchanged
    want = sum(map(word_vector, ["red", "shoes"]))
    assert np.allclose(v[0], want / np.linalg.norm(want), atol=1e-6)


def test_only_empty_texts_need_no_model():
    assert not te.embed_products(["", ""], never).any()


def put(row, value):
    def change(table):
        table[row] = value
        return table
    return change


@pytest.mark.parametrize("change, message", [
    (put((1, 5), np.nan), "NaN or infinite"), (put((1, 5), np.inf), "NaN or infinite"),
    (put(1, 0.0), "vector of zeros"), (lambda t: t[:, :100], "returned a table"),
    (lambda t: t[:-1], "returned a table")])
def test_bad_model_output_stops_and_saves_nothing(tmp_path, change, message):
    ids, texts = te.product_texts(toy_items(), INDEX)
    with pytest.raises(SystemExit, match=message):
        te.saved_or_new(tmp_path / "s", ids, texts, SETTINGS, FakeModel(change))
    assert not (tmp_path / "s").exists()


# ---------------------------------------------------------------------- saved files
@pytest.fixture
def saved(tmp_path):
    folder = tmp_path / "step3a"
    ids, texts = te.product_texts(toy_items(), INDEX)
    vectors, info, again = te.saved_or_new(folder, ids, texts, SETTINGS, FakeModel())
    assert not again
    return folder, ids, texts, vectors, info


def contents(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_saved_vectors_are_used_again_without_the_model(saved):
    folder, ids, texts, vectors, info = saved
    before = contents(folder)
    assert set(before) == {"text_embeddings.npy", "text_embeddings.json"}
    v, i, again = te.saved_or_new(folder, ids, texts, SETTINGS, never)
    assert again and np.array_equal(v, vectors) and i == info == json.loads(
        before["text_embeddings.json"])
    assert contents(folder) == before
    assert {k: info[k] for k in SETTINGS} == SETTINGS
    assert (info["n_products"], info["dims"], info["model_version"]) == (4, 384, "abc123")
    assert (info["n_empty_text"], info["n_cut_off"]) == (1, 1)     # only b2 has more than 4 words


@pytest.mark.parametrize("change, message", [
    ({"text_model": "other/model"}, "text_model: saved 'fake/model', now 'other/model'"),
    ({"max_word_pieces": 5}, "max_word_pieces: saved 4, now 5"), ({"batch_size": 9}, "batch_size"),
    ("text", "texts_sha256"), ("id", "texts_sha256"), ("fewer", "n_products: saved 4, now 3")])
def test_a_change_stops_and_keeps_the_files(saved, change, message):
    folder, ids, texts, *_ = saved
    before, settings = contents(folder), SETTINGS
    if change == "text":
        texts = [*texts[:3], "only a new description"]
    elif change == "id":
        ids = [*ids[:3], "d5"]
    elif change == "fewer":
        ids, texts = ids[:3], texts[:3]
    else:
        settings = {**SETTINGS, **change}
    with pytest.raises(SystemExit, match=f"do not match this run: .*{message}"):
        te.saved_or_new(folder, ids, texts, settings, never)
    assert contents(folder) == before


@pytest.mark.parametrize("name, message", [
    ("text_embeddings.npy", "damaged or was changed"), ("text_embeddings.json", "unreadable")])
def test_a_damaged_file_stops(saved, name, message):
    folder, ids, texts, *_ = saved
    path = folder / name
    path.write_bytes(path.read_bytes()[:-5])
    before = contents(folder)
    with pytest.raises(SystemExit, match=message):
        te.saved_or_new(folder, ids, texts, SETTINGS, never)
    assert contents(folder) == before


@pytest.mark.parametrize("left, gone", [("text_embeddings.npy", "text_embeddings.json"),
                                        ("text_embeddings.json", "text_embeddings.npy")])
def test_only_one_file_stops_and_says_how_to_fix_it(saved, left, gone):
    folder, ids, texts, vectors, _ = saved
    (folder / gone).unlink()
    before = contents(folder)
    with pytest.raises(SystemExit) as e:
        te.saved_or_new(folder, ids, texts, SETTINGS, never)
    text = str(e.value)
    assert f"{gone} is missing" in text and f"delete this one file by hand: {left} in" in text
    assert "step3a/" in text and "run the step again" in text
    assert contents(folder) == before                              # never deleted by the code
    (folder / left).unlink()                                       # following the advice works
    v, _, again = te.saved_or_new(folder, ids, texts, SETTINGS, FakeModel())
    assert not again and np.array_equal(v, vectors)


def test_a_crash_while_saving_leaves_nothing_that_is_used(tmp_path, monkeypatch):
    ids, texts = te.product_texts(toy_items(), INDEX)

    def half(f, table):
        f.write(b"half a file")
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr(te.np, "save", half)
        with pytest.raises(OSError, match="disk full"):
            te.saved_or_new(tmp_path, ids, texts, SETTINGS, FakeModel())
    assert not te.both_saved(tmp_path)
    fake = FakeModel()
    _, _, again = te.saved_or_new(tmp_path, ids, texts, SETTINGS, fake)
    assert not again and fake.loads == [SETTINGS]
    assert set(contents(tmp_path)) == {"text_embeddings.npy", "text_embeddings.json"}


def test_save_new_never_overwrites(saved):
    folder, _, _, vectors, info = saved
    before = contents(folder)
    with pytest.raises(SystemExit, match="never overwritten"):
        te.save_new(folder, vectors * 0, info)
    after = contents(folder)
    assert {n: after[n] for n in before} == before


# ---------------------------------------------------------------------- the real model
def test_clear_message_without_gpu_or_package(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit, match="no GPU found.*T4 GPU"):
        te.load_text_model(**SETTINGS)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(te.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="pip install sentence-transformers"):
        te.load_text_model(**SETTINGS)
