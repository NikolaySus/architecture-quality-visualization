import json
import struct
import subprocess

import numpy as np
import pytest

from research.model_representation import weights as w


def write_safe(path, tensors, metadata=None):
    info = {"__metadata__": metadata or {"format": "pt"}}
    contents = []
    offset = 0
    for name, a in tensors.items():
        a = np.ascontiguousarray(a, dtype="<f4")
        info[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [offset, offset+a.nbytes]}
        contents.append(a.tobytes())
        offset += a.nbytes
    header = json.dumps(info).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(contents))


WORD = "embeddings.word_embeddings.weight"
Q0 = "encoder.layer.0.attention.self.query.weight"
K0 = "encoder.layer.0.attention.self.key.weight"
Q1 = "encoder.layer.1.attention.self.query.weight"


def fixture(root, embedding, attention, perm=np.arange(4), *, nested=False):
    folder = root/"0_Transformer" if nested else root
    folder.mkdir(parents=True, exist_ok=True)
    names = [WORD, Q0, Q1, "unused_cls.weight"]
    arrs = [embedding, attention, .5*attention, np.full((3, 3), 100.)]
    for i, (name, a) in enumerate(zip(names, arrs)):
        write_safe(folder/f"{i}.safetensors", {name: a}, {K0: Q0} if name == Q0 else {})
    (folder/"model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {k: f"{i}.safetensors" for i, k in enumerate(names)}}))
    (folder/"tokenizer.json").write_text(json.dumps({"перестановка": perm.tolist()}), encoding="utf8")
    entries = w.tensor_inventory(folder)
    ports = {name: dict(entries[name], tensor=name, layer=None if name == WORD else 1 if name == Q1 else 0)
             for name in (WORD, Q0, K0, Q1)}
    for p in ports.values():
        p["file"] = (folder / p["file"]).relative_to(root).as_posix()
    return {"ports": ports}


def synthetic_ids(folder):
    # Row renumbering must move the vocabulary and all its embedding rows together.
    permutation = json.loads((folder/"tokenizer.json").read_bytes())["перестановка"]
    words = sorted({word for group in w.LEXICAL_TRIPLETS.values() for tri in group for word in tri})
    return {word: [permutation[i % 4]] for i, word in enumerate(words)}


def test_weights_bindings_permutation_aliases_and_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "_token_ids", synthetic_ids)
    v = np.array([[1, 3, 0], [3, 3, 4], [-1, 2, 0], [1, -3, 2]], dtype="f4")
    q = np.array([[1, 0, -1], [4, 2, 0], [0, 3, -2]], dtype="f4")
    g = fixture(tmp_path/"a", v, q)
    a = w.build_weights(tmp_path/"a", g)
    assert a == w.build_weights(tmp_path/"a", g)
    assert a["descriptors"]["parameter_count"] == v.size + 2*q.size
    assert a["descriptors"]["baseline_l2"] == pytest.approx(np.sqrt((v*v).sum() + 1.25*(q*q).sum()))
    assert a["tensors"][K0]["alias_of"] == Q0
    assert a["tensors"][Q0]["ports"] == sorted([Q0, K0])
    assert a["tensors"]["unused_cls.weight"]["ports"] == []
    perm = np.array([2, 0, 3, 1])
    chan = [1, 2, 0]
    h = fixture(tmp_path/"b", v[np.argsort(perm)][:,chan], q[chan][:,chan], perm, nested=True)
    b = w.build_weights(tmp_path/"b", h)
    assert a["descriptors"] == pytest.approx(b["descriptors"])
    assert a["lexical"]["token_ids"] != b["lexical"]["token_ids"]
    assert a["files_sha256"] != b["files_sha256"]
    assert b["tensors"][WORD]["file"].startswith("0_Transformer/")
    h["ports"][Q0]["shape"] = [2, 3]
    with pytest.raises(ValueError, match="binding"):
        w.build_weights(tmp_path/"b", h)


def test_moments_and_coverage_ties():
    A = np.diag(np.array([3., 1., 0.]))
    s = w._stats(A, "F64", token_table=False)
    assert s["participation_rank"] == pytest.approx((9+1)**2/(9**2+1))
    flat = w._stats(np.zeros((6, 4)), "F64", token_table=True)
    assert flat["centered_rank_fraction"] == 0
    assert flat["leading_energy_fraction"] == 0
    words = {wrd: [] for g in w.LEXICAL_TRIPLETS.values() for tri in g for wrd in tri}
    details, scores = w._lexical(A, words)
    assert len(details["triplets"]) == 24
    assert scores["lexical_coverage"] == 0 and scores["lexical_win_fraction"] == .5
    words = {word: [0, 1] for word in words}
    _, scores = w._lexical(A, words)
    assert scores["lexical_coverage"] == 1 and scores["lexical_win_fraction"] == .5


def test_bfloat_decoding_and_shard_corruption(tmp_path):
    bf = np.array([0x3f80, 0xc000], dtype="<u2")
    assert np.array_equal(w._number_array(bf, "BF16", float), [1, -2])
    path = tmp_path / "model.safetensors"
    write_safe(path, {"x": np.ones(2)})
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="offset"):
        w.tensor_inventory(tmp_path)
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="shard"):
        w.tensor_inventory(tmp_path)


def test_torch_shared_view_inventory_when_local_runtime_available(tmp_path):
    try:
        runtime = w._runtime()
    except RuntimeError:
        pytest.skip("Optional torch checkpoint runtime not provisioned")
    script = ("import torch,sys; x=torch.arange(24.).reshape(4,6); "
              "torch.save({'base':x, 'shared':x, 'other_view':x.T},sys.argv[1])")
    subprocess.run([str(runtime), "-I", "-c", script, str(tmp_path/"pytorch_model.bin")], check=True)
    result = w.tensor_inventory(tmp_path)
    assert result["shared"]["alias_of"] == "base"
    assert result["other_view"]["alias_of"] is None
    assert result["other_view"]["shape"] == [6,4]
