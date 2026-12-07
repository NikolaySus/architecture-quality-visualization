"""Prepare compact, operator-facing views of one already published generation."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .lexeme_profiles import lexical_profiles
from .storage import atomic_json, digest_file
from .tensor_export import MAX_BYTES, export_tensor
from .tensor_probes import probe_tensor


def _size(directory):
    return sum(path.stat().st_size for path in directory.iterdir() if path.is_file())


def prepare_tensor(workspace, *, max_bytes=MAX_BYTES):
    from .lexical_count_probes import probe_lexical_counts
    from .tensor_leaves import LeafView, check_leaf_connectivity, prepare_leaf_view
    from .tensor_paths import prepare_path_index
    from .tensor_text import export_text_order

    with workspace.lock():
        generation = workspace.generation()
        if not generation:
            raise ValueError("Для экспорта требуется собранный граф")
        database = workspace.database(generation)
        root = workspace.root / "tensor"
        topology = root / generation["id"]
        order = root / (generation["id"] + "-text")
        profiles = root / (generation["id"] + "-lexemes.npz")
        leaves = root / (generation["id"] + "-leaves.npz")
        paths = root / (generation["id"] + "-paths")
        manifest = export_tensor(database, topology, max_bytes=max_bytes)
        text_order = export_text_order(database, topology, order, max_bytes=max_bytes)
        path_index = prepare_path_index(topology, paths, max_bytes=max_bytes - _size(order), database=database)
        probes = probe_tensor(database, topology)
        with TemporaryDirectory(dir=root) as temporary:
            candidate = Path(temporary) / "lexemes.npz"
            leaf_candidate = Path(temporary) / "leaves.npz"
            leaf_view = prepare_leaf_view(topology, leaf_candidate, database=database)
            residual = check_leaf_connectivity(LeafView(topology, leaf_candidate))
            original = generation.get("diagnostics", {}).get("text_connectivity", {}).get("components")
            if original is not None and residual["components"] != original:
                raise ValueError("Изменилось число слабых компонент при переносе листьев в свойства")
            leaf_view["weak_connectivity"] = residual
            lexical = lexical_profiles(topology, candidate)
            sizes = {
                "sqlite": database.stat().st_size,
                "topology": _size(topology),
                "text_order": _size(order),
                "typed_paths": _size(paths),
                "leaf_properties": leaf_candidate.stat().st_size,
                "lexeme_profiles": candidate.stat().st_size if candidate.exists() else 0,
            }
            from .correspondences import correspondence_path
            supplemental = correspondence_path(database)
            if supplemental.is_file():
                sizes["correspondences"] = supplemental.stat().st_size
            enriched = root / (generation["id"] + "-enriched")
            if enriched.is_dir():
                sizes["enrichment"] = sum(p.stat().st_size for p in enriched.rglob("*") if p.is_file())
            if sum(sizes.values()) > max_bytes:
                raise ValueError(f"Полный комплект превышает лимит {max_bytes} байт")
            if candidate.exists():
                lexical["sql_probes"] = probe_lexical_counts(database, candidate)
                lexical["profile_sha256"] = digest_file(candidate)
                candidate.replace(profiles)
            elif profiles.exists():
                raise ValueError("Существующий профиль не согласуется с доступными входами")
            leaf_view["sha256"] = digest_file(leaf_candidate)
            leaf_candidate.replace(leaves)
        result = {
            "generation": generation["id"], "graph_sha256": generation["fingerprints"]["graph"],
            "topology": manifest["round_trip"], "probes": probes, "lexical_experiment": lexical,
            "text_order": text_order, "path_index": path_index, "leaf_view": leaf_view,
            "bytes": sizes, "total_bytes": sum(sizes.values()), "limit": max_bytes,
        }
        target = workspace.root / "analysis" / f"tensor-preparation-{generation['id']}.json"
        atomic_json(target, result)
        return {"generation": generation["id"], "bytes": sizes, "total_bytes": result["total_bytes"],
                "report": str(target)}
