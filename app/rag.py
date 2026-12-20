import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_FILE = "data/support_policies.md"

def load_policy_chunks() -> list[str]:
    if not os.path.exists(POLICY_FILE):
        raise FileNotFoundError(f"Policy file not found at {POLICY_FILE}")

    with open(POLICY_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = [section.strip() for section in text.split("\n## ") if section.strip()]
    return chunks

def query_policies(query: str, k: int = 2) -> str:
    chunks = load_policy_chunks()
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(chunks + [query])

    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    top_indices = scores.argsort()[::-1][:k]

    matched = [chunks[i] for i in top_indices if scores[i] > 0]
    return "\n\n".join(matched) if matched else chunks[0]

if __name__ == "__main__":
    print("✅ Policy Retriever Ready! Loaded sections:", len(load_policy_chunks()))
    print("\n--- Test Query: Refund over 5000 ---")
    print(query_policies("Customer wants a refund of 12000 rupees"))
