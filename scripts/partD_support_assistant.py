
import json
from app.rag_engine import answer_question

with open("data/golden_set.json", encoding="utf-8") as f:
    golden = json.load(f)

results = []

for row in golden:
    question = row.get("question", row.get("query", ""))
    expected = row["expected_doc_id"]

    response = answer_question(question)

    actual = response["sources"][0] if response["sources"] else "REFUSED"
    results.append({
        "question": question,
        "expected": expected,
        "actual": actual,
        "correct": actual == expected,
        "refused": response["refused"]
    })

accuracy = sum(r["correct"] for r in results) / len(results) if results else 0

with open("reports/partD_support_assistant.md", "w", encoding="utf-8") as f:
    f.write("# Part D - RAG Support Assistant\n\n")
    f.write("## Retrieval architecture\n\n")
    f.write("- Dense retrieval using all-MiniLM-L6-v2 embeddings.\n")
    f.write("- Keyword retrieval using BM25.\n")
    f.write("- Hybrid ranking: 60% dense similarity and 40% BM25 score.\n")
    f.write("- Input and output safety guards.\n")
    f.write("- Grounded policy responses with source document IDs.\n\n")
    f.write("## Golden-set evaluation\n\n")
    f.write(f"- Questions evaluated: {len(results)}\n")
    f.write(f"- Correct document retrievals: {sum(r['correct'] for r in results)}\n")
    f.write(f"- Retrieval accuracy: {accuracy:.4f}\n\n")
    f.write("| Question | Expected | Retrieved | Correct |\n")
    f.write("|---|---|---|---|\n")

    for r in results:
        question = r["question"].replace("|", "/")
        f.write(
            f"| {question} | {r['expected']} | "
            f"{r['actual']} | {r['correct']} |\n"
        )

print(f"RAG evaluation complete: {accuracy:.2%} accuracy")
