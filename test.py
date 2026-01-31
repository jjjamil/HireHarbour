import requests

questions = [
    "What risks does the company mention related to competition?",
    "How does the company generate revenue?",
    "What is the CEO's favorite book?"
]

for q in questions:
    print("\nQUESTION:", q)
    response = requests.post(
        "http://127.0.0.1:8000/ask",
        json={"question": q}
    )
    result = response.json()
    print("ANSWER:\n", result["answer"])
    print("=" * 80)