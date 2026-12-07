import json
import sqlite3

import pytest

from research.language_resources import pipeline
from research.language_resources.correspondences import _logical_digest, correspondence_path, prepare_correspondences
from research.language_resources.correspondence_validation import validate_source_context
from research.language_resources.context_correspondence import CONTEXT_LEMMA
from research.language_resources.storage import Workspace, digest_file
from research.language_resources.warehouse import rebuild


def test_source_context_validation_empty_partial_and_published_ambiguity(tmp_path):
    ws = Workspace(tmp_path / "work")
    with pytest.raises(ValueError, match="active graph generation"):
        validate_source_context(ws)
    ud, soc = tmp_path / "ud", tmp_path / "soc"
    ud.mkdir()
    soc.mkdir()
    blocks = []
    for i, (text, lemma) in enumerate([("Стали", "сталь"), ("стали", "стать"), ("Потом", "потом")], 1):
        (soc / f"small_{i}.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg">'
            f'<g class="graph"><text>{text}</text></g></svg>', encoding="utf-8")
        blocks.append(f"# text = {text}\n# sent_id = article.xml_{i}\n"
                      f"1\t{text}\t{lemma}\tNOUN\t_\t_\t0\troot\t_\t_")
    (ud / "ru_syntagrus-ud-dev.conllu").write_text("\n\n".join(blocks), encoding="utf-8-sig")
    pipeline.import_local(ws, "ud", ud)
    rebuild(ws)
    prepare_correspondences(ws)
    partial = validate_source_context(ws)
    assert partial["verified_evidence_rows"] == 0 and partial["source_files_sha256_verified"] == {}
    pipeline.import_local(ws, "semontocor", soc)
    rebuild(ws)
    prepare_correspondences(ws)
    layer = correspondence_path(ws.database())
    before = digest_file(layer)
    result = validate_source_context(ws)
    assert result["per_scope"][CONTEXT_LEMMA] == {"existing": 2}
    assert result["source_files_sha256_verified"] == {"ud": 1, "semontocor": 2}
    assert digest_file(layer) == before

    with sqlite3.connect(layer) as db:
        ident, data = db.execute("SELECT id,evidence FROM edge WHERE predicate=(SELECT axis FROM predicate WHERE name=?) LIMIT 1",
                                 (CONTEXT_LEMMA,)).fetchone()
        altered = json.loads(data)
        altered["published_ud_lemma"] = "сталь" if altered["published_ud_lemma"] == "стать" else "стать"
        db.execute("UPDATE edge SET evidence=? WHERE id=?", (json.dumps(altered), ident))
        db.execute("UPDATE metadata SET value=? WHERE key='sha256'", (_logical_digest(db),))
    with pytest.raises(ValueError, match="Published UD lemma disagrees"):
        validate_source_context(ws)
    with sqlite3.connect(layer) as db:
        db.execute("UPDATE edge SET evidence=? WHERE id=?", (data, ident))
        db.execute("UPDATE metadata SET value=? WHERE key='sha256'", (_logical_digest(db),))
    file = ws.snapshot("ud")[0] / "payload" / "ru_syntagrus-ud-dev.conllu"
    file.write_bytes(file.read_bytes().replace(b"\tNOUN\t_\t_\t", b"\tNOUN\t_\tTypo=Yes\t"))
    with pytest.raises(ValueError, match="file digest mismatch"):
        validate_source_context(ws)
