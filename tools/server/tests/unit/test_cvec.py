import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from utils import *

# gguf-py lives in the repo root, it is used to create a tiny control vector on the fly
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "gguf-py"))
import gguf  # noqa: E402

# stories15M_MOE dimensions, adjust if the preset model changes
N_EMBD  = 288
N_LAYER = 6

server = ServerPreset.stories15m_moe()


def make_cvec(path: str, seed: int, magnitude: float = 5.0) -> str:
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(path, "controlvector")
    writer.add_string("controlvector.model_hint", "llama")
    writer.add_uint32("controlvector.layer_count", N_LAYER)
    for il in range(1, N_LAYER + 1):  # layer indices are 1-based
        writer.add_tensor(f"direction.{il}", (rng.standard_normal(N_EMBD) * magnitude).astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    tmp = tempfile.mkdtemp()
    server.control_vectors = [
        make_cvec(f"{tmp}/a.gguf", seed=1),
        make_cvec(f"{tmp}/b.gguf", seed=2),
    ]
    server.temperature = 0.0
    server.seed = 42


def complete() -> str:
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time",
        "n_predict": 16,
        "temperature": 0.0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body["content"]


def test_get_cvectors():
    server.start()
    res = server.make_request("GET", "/cvectors")
    assert res.status_code == 200
    assert [c["id"] for c in res.body] == [0, 1]
    assert all(c["path"].endswith(".gguf") for c in res.body)
    assert all(c["scale"] == 1.0 for c in res.body)


def test_set_cvectors_updates_scale_and_output():
    server.start()
    out_default = complete()

    res = server.make_request("POST", "/cvectors", data=[{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}])
    assert res.status_code == 200
    out_off = complete()

    res = server.make_request("GET", "/cvectors")
    assert [c["scale"] for c in res.body] == [0.0, 0.0]

    # big random directions must change the output compared to no control vector
    assert out_default != out_off

    # restoring the scales restores the output (also proves the prompt cache was invalidated)
    res = server.make_request("POST", "/cvectors", data=[{"id": 0, "scale": 1.0}, {"id": 1, "scale": 1.0}])
    assert res.status_code == 200
    assert complete() == out_default


def test_set_cvectors_partial_update_keeps_others():
    server.start()
    res = server.make_request("POST", "/cvectors", data=[{"id": 1, "scale": 0.25}])
    assert res.status_code == 200
    res = server.make_request("GET", "/cvectors")
    assert [c["scale"] for c in res.body] == [1.0, 0.25]


@pytest.mark.parametrize("body", [[{"id": 5, "scale": 1.0}], [{"id": -1, "scale": 1.0}]])
def test_set_cvectors_invalid_id(body):
    server.start()
    res = server.make_request("POST", "/cvectors", data=body)
    assert res.status_code == 400


def test_set_cvectors_body_must_be_array():
    server.start()
    res = server.make_request("POST", "/cvectors", data={"id": 0, "scale": 1.0})
    assert res.status_code == 400


def test_cvectors_none_loaded():
    global server
    server.control_vectors = None
    server.start()
    res = server.make_request("GET", "/cvectors")
    assert res.status_code == 200
    assert res.body == []
    res = server.make_request("POST", "/cvectors", data=[{"id": 0, "scale": 1.0}])
    assert res.status_code == 400
