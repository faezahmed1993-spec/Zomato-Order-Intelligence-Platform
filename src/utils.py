from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]
def ensure_dirs():
    for name in ["data","models","reports","experiments","logs","docs","chroma_store"]:
        (ROOT/name).mkdir(parents=True, exist_ok=True)
def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")
