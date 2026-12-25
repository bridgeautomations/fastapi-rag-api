import math

def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def get_embedding(client, text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return response.data[0].embedding


def load_knowledge(client, filepath="knowledge.txt"):
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    index = []
    for line in lines:
        index.append({
            "text": line,
            "embedding": get_embedding(client, line),
        })
    return index


def retrieve_top_chunks(client, question, index, top_k=2):
    question_vec = get_embedding(client, question)

    scored = []
    for item in index:
        score = cosine_similarity(question_vec, item["embedding"])
        scored.append({
            "text": item["text"],
            "score": round(score, 4),
        })

    scored.sort(key=lambda item: item["score"], reverse=True)  # highest score first
    return scored[:top_k]