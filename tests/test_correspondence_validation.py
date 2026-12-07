import json
import sqlite3

import pytest

from research.language_resources import pipeline
from research.language_resources.correspondences import _logical_digest, correspondence_path, prepare_correspondences
from research.language_resources.correspondence_validation import validate_source_sentences
from research.language_resources.storage import Workspace, digest_file
from research.language_resources.warehouse import rebuild


def test_verify_published_links_against_nested_local_snapshots(tmp_path):
    workspace = Workspace(tmp_path / "work")
    ud, soc = tmp_path / "ud", tmp_path / "soc"
    conllu = ud / "local-copy" / "files" / "ru_syntagrus-ud-dev.conllu"
    conllu.parent.mkdir(parents=True)
    svgs = soc / "user-download"
    svgs.mkdir(parents=True)
    blocks = []
    for i in range(1, 8):
        ud_text = f"Строка номер {i}."
        soc_text = ud_text if i != 4 else "Отредактированная соседняя строка."
        (svgs / f"example_{i}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg"><g class="graph"><text> {soc_text}</text></g></svg>',
            encoding="utf-8")
        blocks.append(f"# sent_id = article.xml_{i + 10}\n# text = {ud_text}\n"
                      f"1\t{ud_text}\tстрока\tNOUN\t_\t_\t0\troot\t_\t_")
    conllu.write_text("\n\n".join(blocks), encoding="utf-8-sig")
    for source, path in (("ud", ud), ("semontocor", soc)):
        pipeline.import_local(workspace, source, path, complete=True)
    generation = rebuild(workspace)
    prepare_correspondences(workspace)
    layer = correspondence_path(workspace.database())
    before = digest_file(layer)
    result = validate_source_sentences(workspace)
    assert result["generation"] == generation["id"]
    assert result["sentences"] == 2 and result["anchor_uses"] == 4 and result["neighbor_uses"] == 2
    assert result["files_verified"] == {"semontocor": 4, "ud": 1}
    assert digest_file(layer) == before

    # Corrupt the declared neighbor coordinate while keeping the layer internally hash-consistent.
    with sqlite3.connect(layer) as conn:
        identifier, raw = conn.execute("""SELECT e.id,e.evidence FROM edge e JOIN predicate p ON p.axis=e.predicate
            WHERE p.name='alignment:same_sentence_occurrence' LIMIT 1""").fetchone()
        evidence = json.loads(raw)
        evidence["matching_neighbors"][0]["offset"] *= -1
        conn.execute("UPDATE edge SET evidence=? WHERE id=?", (json.dumps(evidence), identifier))
        conn.execute("UPDATE metadata SET value=? WHERE key='sha256'", (_logical_digest(conn),))
    with pytest.raises(ValueError, match="immediate neighbor"):
        validate_source_sentences(workspace)

    # A modified artifact must still fail verification, even if no graph evidence changed.
    with sqlite3.connect(layer) as conn:
        conn.execute("UPDATE edge SET evidence=? WHERE id=?", (raw, identifier))
        conn.execute("UPDATE metadata SET value=? WHERE key='sha256'", (_logical_digest(conn),))
    payload = workspace.snapshot("ud")[0] / "payload" / conllu.relative_to(ud)
    payload.write_bytes(payload.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="file digest mismatch"):
        validate_source_sentences(workspace)
