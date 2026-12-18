"""Command-line smoke test: runs sample questions (incl. a follow-up and an
out-of-scope question) and prints answers + sources. Use it to capture sample outputs.

Run:  python -m scripts.test_queries
"""

from src.chain import KnowledgeAssistant

CONVERSATION = [
    "How many days of annual leave do employees get?",
    "What about carry-forward?",                       # tests memory
    "What is the hotel limit for international travel?",
    "How often must I change my password?",
    "Who is the CEO's favourite football team?",       # tests hallucination handling
]


def main():
    assistant = KnowledgeAssistant()
    history = []
    for q in CONVERSATION:
        resp = assistant.answer(q, history)
        print("=" * 80)
        print(f"Q: {q}")
        if resp.standalone_question != q:
            print(f"(rewritten: {resp.standalone_question})")
        print(f"A: {resp.answer}")
        print(f"Sources: {', '.join(resp.sources) or '-'}")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": resp.answer}]


if __name__ == "__main__":
    main()
