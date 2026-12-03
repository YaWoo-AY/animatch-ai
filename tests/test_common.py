import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common  # noqa: E402
import scoring  # noqa: E402


class Resp:
    def __init__(self, headers):
        self.headers = headers


def test_retry_after_reads_the_header_in_any_case_and_falls_back():
    assert common.retry_after(Resp({"Retry-After": "7"})) == 7.0
    assert common.retry_after(Resp({"retry-after": "2.5"})) == 2.5
    assert common.retry_after(Resp({})) is None
    assert common.retry_after(Resp({"Retry-After": "soon"}), default=9) == 9
    assert common.retry_after(object(), default=3) == 3


def test_env_value_prefers_the_environment_then_the_dotenv_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('OTHER=1\nTHING="from-file"\n', encoding="utf-8")
    monkeypatch.delenv("THING", raising=False)
    assert common.env_value("THING", env) == "from-file"
    assert common.env_value("MISSING_ONE", env) == ""
    monkeypatch.setenv("THING", " from-env ")
    assert common.env_value("THING", env) == "from-env"
    assert common.env_value("THING", tmp_path / "none.env") == "from-env"


def test_knn_scores_do_not_depend_on_the_block_size():
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(257, 8))
    V, w = rng.normal(size=(12, 8)), rng.random(12) + 0.1
    whole = scoring.knn_title_scores(mat, V, w, 5, block=10_000)
    for block in (1, 7, 64, 256):
        assert np.allclose(whole, scoring.knn_title_scores(mat, V, w, 5, block=block), rtol=0, atol=1e-12)
    wide = scoring.knn_title_scores(mat, V, w, 50, block=64)        # k larger than the liked set
    assert np.allclose(wide, scoring.knn_title_scores(mat, V, w, 12, block=10_000), rtol=0, atol=1e-12)


def test_loaders_read_once_and_keep_one_centered_copy():
    calls = []
    base = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    def fetch(name, variant):
        calls.append((name, variant))
        return base
    matrices = scoring._cached_loader(fetch)
    assert matrices("minilm", "base") is matrices("minilm", "base")
    assert matrices.centered("minilm", "base") is matrices.centered("minilm", "base")
    assert calls == [("minilm", "base")]
    spec = "minilm@center=1"
    assert scoring.title_matrix(spec, matrices) is matrices.centered("minilm", "base")
    assert scoring.title_matrix("minilm", matrices) is base
    plain = lambda name, variant: base          # a plain function still works, centered on demand
    assert np.allclose(scoring.title_matrix(spec, plain), scoring.centered(base))


def test_genre_matrix_columns_follow_first_seen_order():
    recs = [{"genres": ["B", "A"], "tags": ["C", "A"]}, {"genres": ["A"], "tags": []}]
    m = scoring.genre_matrix(recs)
    assert m.shape == (2, 3)
    assert m[0, 0] > 0 and m[0, 1] > 0 and m[0, 2] > 0          # B, A, C in the order they first appear
    assert m[1, 1] > 0 and m[1, 0] == 0 and m[1, 2] == 0
