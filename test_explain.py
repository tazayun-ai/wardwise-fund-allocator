"""Check the explainer.  Run:  python test_explain.py   (works with or without Ollama running)"""
from app import app

c = app.test_client()
for q, plan in [("Why did Ward 7 get less?", "Fairest"),
                ("What does unfairness mean?", "Balanced"),
                ("Tell me about ward 17", "Balanced"),
                ("zzzz qqqq", "Balanced")]:
    r = c.post("/api/explain", json={"budget": 5000, "question": q, "plan": plan}).get_json()
    print(f"\nQ: {q}  [{plan}]\nmode={r['mode']}  sources={r['sources']}\n{r['answer'][:420]}")
print("\nempty question ->", c.post("/api/explain", json={"question": " "}).status_code)
