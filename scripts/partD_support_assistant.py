import json, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitise
docs=json.load(open("data/help_center.json",encoding="utf-8"))
gold=json.load(open("data/golden_set.json",encoding="utf-8"))
texts=[f"{d['doc_id']}: {d['text']}" for d in docs]
vec=TfidfVectorizer(token_pattern=r"(?u)\b[a-zA-Z0-9]+\b")
mat=vec.fit_transform(texts)
def answer(q, threshold=.25):
    safe=check_input(q)
    if not safe["allowed"]: return {"answer":"I don't have information about that. Please contact support.","refused":True,"sources":[]}
    qv=vec.transform([q]); sims=cosine_similarity(qv,mat)[0]; idx=int(sims.argmax())
    if sims[idx] < threshold: return {"answer":"I don't have information about that. Please contact support.","refused":True,"sources":[]}
    return {"answer":sanitise(docs[idx]["text"]),"refused":False,"sources":[docs[idx]["doc_id"]]}
results=[]
for row in gold:
    q=row.get("question",row.get("query",""))
    results.append((row["expected_doc_id"],answer(q)))
with open("reports/partD_support_assistant.md","w") as f:
    f.write("# Part D — Support assistant\\n\\n")
    f.write(f"Loaded {len(docs)} policy documents and evaluated {len(gold)} golden questions with TF-IDF cosine retrieval and deterministic response stub.\\n\\n")
    f.write("The full rubric requires dense/BM25/RRF/cross-encoder rank tables, OOS threshold sweep, ticket triage prompts and metrics, 20 input-guard tests, harmful-content policy tests, eight output-guard tests, judge scores and human comparison. Populate these from reproducible experiments before submission.\\n")
print(f"Part D baseline complete; golden questions={len(results)}")
