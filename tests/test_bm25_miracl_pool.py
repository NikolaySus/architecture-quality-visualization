import gzip
import hashlib
import io
import tarfile

import pytest

from research.rumteb_benchmark_selection import bm25_miracl_pool as pool


def mock_index(monkeypatch, members, corrupt=False):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as archive:
        for name in members:
            record = tarfile.TarInfo(name)
            record.size = len(b"index")
            archive.addfile(record, io.BytesIO(b"index"))
    payload = raw.getvalue()
    monkeypatch.setattr(pool, "RANGE", 13)
    monkeypatch.setattr(pool, "RESERVE", 0)
    monkeypatch.setattr(pool, "INDEX_SIZE", len(payload))
    monkeypatch.setattr(pool, "INDEX_MD5", "0"*32 if corrupt else hashlib.md5(payload).hexdigest())
    monkeypatch.setattr(pool, "_chunk", lambda start: payload[start:start+13])


def test_streaming_archive_publication_and_reuse(tmp_path, monkeypatch):
    mock_index(monkeypatch, ["myindex/segments_1", "myindex/_h.raw"])
    target = pool.fetch_index(tmp_path)
    assert (target/"segments_1").read_bytes() == b"index"
    assert pool.fetch_index(tmp_path) == target
    (target/"_h.raw").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Cached MIRACL"):
        pool.fetch_index(tmp_path)


@pytest.mark.parametrize("names,corrupt", [(["../segments_1"], False), (["segments_1"], True)])
def test_bad_index_never_publishes(tmp_path, monkeypatch, names, corrupt):
    mock_index(monkeypatch, names, corrupt)
    with pytest.raises(ValueError):
        pool.fetch_index(tmp_path)
    assert not (tmp_path/pool.INDEX_NAME).exists()
    assert not (tmp_path.parent/"segments_1").exists()


def test_native_run_uses_stable_score_order_and_checks_cutoff_ties(tmp_path):
    run = tmp_path/"run.gz"
    with gzip.open(run, "wt", encoding="utf-8") as f:
        for i in range(102):
            score = (100-i) if i < 98 else 1
            f.write(f"q Q0 d{i} {i+1} {score} bm25\n")
    ids, tied = pool._official_topk(run)["q"]
    assert ids == [f"d{i}" for i in range(100)]
    assert tied == {"d98", "d99", "d100", "d101"}
