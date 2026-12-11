"""Build and validate the local policy corpus. Optional Chroma persistence can be layered on."""
import json, re
from pathlib import Path
docs=json.load(open("data/help_center.json",encoding="utf-8"))
texts=[f"{d['doc_id']}: {d['text']}" for d in docs]
Path("chroma_store").mkdir(exist_ok=True)
Path("chroma_store/policy_documents.json").write_text(json.dumps(texts,indent=2),encoding="utf-8")
assert len(texts)==18
assert max(map(len,[d["text"] for d in docs])) <= 130
assert max(map(len,texts)) <= 142
print(f"Policy corpus prepared: {len(texts)} documents; max indexed length={max(map(len,texts))}")
