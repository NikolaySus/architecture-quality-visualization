"""Offline inference on anonymous text and role only. No IDs, pools or judgments enter this worker."""

from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def checksum(path):
    with path.open("rb") as source:
        import hashlib
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def project(model, encoded, mode, device):
    tokens = {k: v.to(device) for k, v in encoded.items()}
    states = model(**tokens).last_hidden_state.float()
    if mode == "cls":
        vectors = states[:, 0, :]
    elif mode == "mean":
        mask = tokens["attention_mask"].unsqueeze(-1)
        vectors = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
    else:
        raise ValueError("Unknown published pooling")
    return torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()


def encode(model, tokenizer, rows, limit, mode, device, budget):
    # Token lengths (including the prefix and specials) define the batching budget.
    words = tokenizer(rows, truncation=True, max_length=limit, padding=False)
    lengths = np.asarray([len(x) for x in words["input_ids"]])
    order = np.argsort(lengths, kind="stable")
    result = np.empty((len(rows), model.config.hidden_size), dtype="<f4")
    start = 0
    while start < len(order):
        end = start + 1
        while (end < len(order) and end - start < 128
               and (end-start+1)*lengths[order[end]] <= budget):
            end += 1
        ix = order[start:end]
        tokens = tokenizer.pad([{k: vals[i] for k, vals in words.items()} for i in ix],
                               padding=True, return_tensors="pt")
        result[ix] = project(model, tokens, mode, device)
        start = end
    if not np.isfinite(result).all() or not np.allclose(np.linalg.norm(result, axis=1), 1., atol=1e-5):
        raise ValueError("Non-finite or invalid embedding norm")
    return result


def worker(catalogue, model_root, control_file, output):
    spec = json.loads(control_file.read_bytes())
    st_config = json.loads((model_root/"sentence_bert_config.json").read_bytes())
    limit = st_config["max_seq_length"]
    pooling = json.loads((model_root/"1_Pooling/config.json").read_bytes())
    selected = [k for k, value in pooling.items() if k.startswith("pooling_mode_") and value is True]
    if selected != [{"cls":"pooling_mode_cls_token","mean":"pooling_mode_mean_tokens"}[spec["pooling"]]]:
        raise ValueError("Pinned pooling contract changed")
    if st_config.get("do_lower_case"):
        raise ValueError("Unsupported sentence-transformers override: do_lower_case")
    modules = [m["type"].split(".")[-1] for m in json.loads((model_root/"modules.json").read_bytes())]
    if modules not in (["Transformer","Pooling"],["Transformer","Pooling","Normalize"]):
        raise ValueError("Unsupported model modules")
    # The CPU and CUDA wheels share the pinned model code and tokenizer versions.
    for name, required in (("torch","2.8.0"),("transformers","4.57.1")):
        if importlib.metadata.version(name).split("+")[0] != required:
            raise ValueError(f"Use pinned {name} {required} for the control encoders")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "fp16 encoder, fp32 pooling" if device == "cuda" else "fp32"
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    source_hash = checksum(catalogue)
    runtime = {"python":sys.version.split()[0],"device":device,"precision":precision,
               "hardware":torch.cuda.get_device_name() if device=="cuda" else os.environ.get("PROCESSOR_IDENTIFIER","CPU"),
               "cuda":torch.version.cuda,"packages":{k:importlib.metadata.version(k) for k in
                   ("torch","transformers","tokenizers","numpy","safetensors")}}
    contract = {"runtime":runtime,"catalog_sha256":source_hash,"model":spec, "limit":limit,
                "worker_sha256":checksum(Path(__file__))}
    signature = sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    target = output/"vectors.npy"
    progress_file = output/"progress.json"
    progress = json.loads(progress_file.read_bytes()) if progress_file.exists() else {}
    if progress.get("signature") == signature and target.is_file() and progress.get("complete"):
        if checksum(target) == progress["sha256"]:
            print("Verified", spec["model"], flush=True)
            return
        raise ValueError("Published encoder vectors failed integrity check")
    prefixes = spec["prefixes"]
    with catalogue.open(encoding="utf8") as f:
        texts = [prefixes[role]+text for role,text in map(json.loads, f)]
    tokenizer = AutoTokenizer.from_pretrained(model_root, local_files_only=True, trust_remote_code=False,
                                               use_fast=True)
    model = AutoModel.from_pretrained(model_root, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True, attn_implementation="sdpa").eval()
    # Short, medium and long real inputs are sampled without any judgments.
    check_ix = np.unique(np.linspace(0,len(texts)-1,min(12,len(texts)),dtype=int))
    check_texts = [texts[i] for i in check_ix]
    with torch.inference_mode():
        cpu = encode(model, tokenizer, check_texts, limit, spec["pooling"], "cpu", 2048)
        if device == "cuda":
            model.half().cuda()
        actual = encode(model, tokenizer, check_texts, limit, spec["pooling"], device, 2048)
        error = float(np.max(np.abs(actual@actual.T - cpu@cpu.T)))
        if error > .005:
            raise ValueError(f"CPU FP32 check exceeds tolerance: {error}")
        part = output/"vectors.incomplete.npy"
        blocks = progress.get("blocks", {}) if progress.get("signature") == signature and part.exists() else {}
        vectors = (np.load(part, mmap_mode="r+") if blocks else
                   np.lib.format.open_memmap(part, mode="w+", dtype="<f4", shape=(len(texts),cpu.shape[1])))
        chunk = 2048
        if vectors.shape != (len(texts),cpu.shape[1]):
            raise ValueError("Unexpected checkpoint shape")
        for start in range(0,len(texts),chunk):
            end = min(start+chunk,len(texts))
            if blocks.get(str(start)) == sha256(vectors[start:end].tobytes()).hexdigest():
                continue
            tic = time.monotonic()
            batch = encode(model, tokenizer, texts[start:end], limit, spec["pooling"], device,
                           4096 if device=="cuda" else 2048)
            vectors[start:end] = batch
            vectors.flush()
            blocks[str(start)] = sha256(batch.tobytes()).hexdigest()
            write_json(progress_file, {"signature":signature,"blocks":blocks,"complete":False})
            if start==0 or end==len(texts) or (start//chunk)%12==0:
                print(f"{spec['model']}: {end}/{len(texts)} texts, {len(batch)/(time.monotonic()-tic):.0f}/s",flush=True)
        del vectors
        part.replace(target)
    write_json(progress_file, {"signature":signature,"complete":True,"shape":[len(texts),cpu.shape[1]],
                               "sha256":checksum(target),"contract":contract,
                               "cpu_fp32_control":{"texts":len(cpu),"max_gram_abs_error":error,
                                                   "cosine_per_text_min":float((cpu*actual).sum(1).min())}})


if __name__=="__main__":
    worker(*(Path(p) for p in sys.argv[1:]))
