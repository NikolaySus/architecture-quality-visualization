"""CPU FP32 agreement with cached encoder rankings on small unlabeled candidate lists."""

from pathlib import Path
import json
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def cpu_agreement(input_file, spec_file, checkpoint, output):
    spec = json.loads(spec_file.read_bytes())
    sample = json.loads(input_file.read_bytes())
    limit = json.loads((checkpoint / "sentence_bert_config.json").read_bytes())["max_seq_length"]
    model = (
        AutoModel.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        .eval()
        .cpu()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    torch.set_num_threads(4)
    totals = {"pairs": 0, "same_order": 0, "close_pairs": 0, "close_changed": 0, "duplicated_ties": 0}
    max_error = 0.0
    with torch.inference_mode():
        for row in sample:
            # The duplicated last candidate is an exact tie independent of judgment.
            texts = [spec["prefixes"]["query"] + row["query"]]
            texts.extend(spec["prefixes"]["passage"] + s for s in row["passages"])
            tokens = tokenizer(texts, padding=True, truncation=True, max_length=limit, return_tensors="pt")
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = hidden[:, 0, :] if spec["pooling"] == "cls" else (hidden * mask).sum(1) / mask.sum(1)
            unit = torch.nn.functional.normalize(pooled, dim=1).numpy()
            cpu = np.einsum("ij,j->i", unit[1:], unit[0], optimize=False)
            other = np.asarray(row["scores"], dtype=np.float32)
            max_error = max(max_error, float(np.max(abs(cpu - other))))
            i, j = np.triu_indices(len(cpu), 1)
            delta = cpu[i] - cpu[j]
            stable = np.sign(delta) == np.sign(other[i] - other[j])
            close = np.abs(delta) <= 0.001
            totals["pairs"] += len(i)
            totals["same_order"] += int(stable.sum())
            totals["close_pairs"] += int(close.sum())
            totals["close_changed"] += int((close & ~stable).sum())
            if other[-1] != other[-2] or abs(float(cpu[-1] - cpu[-2])) > 2e-6:
                raise ValueError("Repeated passage failed numerical tie check")
            totals["duplicated_ties"] += 1
    if max_error > 0.005:
        raise ValueError(f"Reference retrieval scores exceed CPU FP32 tolerance: {max_error}")
    output.write_text(
        json.dumps(
            {
                **totals,
                "queries": len(sample),
                "max_abs_cosine_error": max_error,
                "near_tie_threshold": 0.001,
                "cpu_fp32_tolerance": 0.005,
            },
            sort_keys=True,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    cpu_agreement(*(Path(v) for v in sys.argv[1:]))
