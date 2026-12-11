from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import joblib, json, time
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitise
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app=FastAPI(title="Zomato Order Intelligence API",version="1.0.0")
eta_model=None; cancel_model=None; threshold=.5
support_docs = json.load(open("data/help_center.json", encoding="utf-8"))

support_texts = [
    f"{d['doc_id']}: {d['text']}" for d in support_docs
]

support_vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b[a-zA-Z0-9]+\b"
)

support_matrix = support_vectorizer.fit_transform(support_texts)
class OrderRequest(BaseModel):
    restaurant_id:int
    city:str
    items:int=Field(ge=1)
    order_value_inr:float=Field(gt=0)
    distance_km:float=Field(ge=0)
    prep_time_min:float=Field(ge=0)
    rider_load:int=Field(ge=0)
    weather:str
    payment_mode:str="upi"
    promo_used:int=Field(ge=0,le=1)
    order_ts:str="2026-01-01 12:00"
class Question(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
@app.on_event("startup")
def load_models():
    global eta_model,cancel_model,threshold
    if Path("models/eta_pipeline.joblib").exists(): eta_model=joblib.load("models/eta_pipeline.joblib")
    if Path("models/cancel_pipeline.joblib").exists(): cancel_model=joblib.load("models/cancel_pipeline.joblib")
    if Path("models/cancel_threshold.json").exists(): threshold=json.load(open("models/cancel_threshold.json"))["threshold"]
@app.get("/")
def root(): return {"message":"Zomato Order Intelligence API"}
@app.get("/health")
def health(): return {"status":"ok"}
@app.get("/info")
def info(): return {"eta_model":"RandomForestRegressor pipeline","cancel_model":"RandomForestClassifier pipeline","version":"1.0.0"}
@app.post("/predict/eta")
def predict_eta(req:OrderRequest):
    if eta_model is None: raise HTTPException(503,"Train the ETA model first.")
    start=time.perf_counter(); value = float(eta_model.predict(pd.DataFrame([req.model_dump()]))[0])
    _log("/predict/eta",value,time.perf_counter()-start)
    return {"eta_minutes":value,"model_version":"1.0.0"}
@app.post("/predict/cancel-risk")
def predict_cancel(req:OrderRequest):
    if cancel_model is None: raise HTTPException(503,"Train the cancellation model first.")
    start=time.perf_counter(); p = float(cancel_model.predict_proba(pd.DataFrame([req.model_dump()]))[0, 1])
    _log("/predict/cancel-risk",p,time.perf_counter()-start)
    return {"cancel_probability":p,"flag":bool(p>=threshold),"threshold":threshold,"model_version":"1.0.0"}
@app.post("/support/ask")
def support(req: Question):
    guard = check_input(req.question)

    refusal = "I don't have information about that. Please contact support."

    if not guard["allowed"]:
        return {
            "answer": refusal,
            "refused": True,
            "sources": [],
            "guardrail": guard
        }

    query_vector = support_vectorizer.transform([req.question])

    similarities = cosine_similarity(
        query_vector, support_matrix
    )[0]

    best_index = int(similarities.argmax())
    best_score = float(similarities[best_index])

    if best_score < 0.30:
        return {
            "answer": refusal,
            "refused": True,
            "sources": [],
            "guardrail": guard
        }

    answer_text = sanitise(support_docs[best_index]["text"])

    return {
        "answer": answer_text,
        "refused": False,
        "sources": [support_docs[best_index]["doc_id"]],
        "similarity_score": best_score,
        "guardrail": guard
    }
def _log(endpoint,prediction,latency):
    Path("logs").mkdir(exist_ok=True)
    import datetime
    row={"timestamp":datetime.datetime.now(datetime.timezone.utc).isoformat(),"model_version":"1.0.0",
         "endpoint":endpoint,"prediction":prediction,"confidence":None,"latency_ms":latency*1000}
    with open("logs/predictions.jsonl","a") as f:f.write(json.dumps(row)+"\n")
