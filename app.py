from flask import Flask, request, jsonify, render_template
import chromadb
import requests

app = Flask(__name__)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="documents")


def get_embedding(text):

    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={
            "model": "nomic-embed-text",
            "prompt": text
        }
    )

    return response.json()["embedding"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():

    question = request.json["question"]

    question_embedding = get_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=8
    )

    docs = results["documents"][0]

    print("\nRetrieved Chunks:\n")
    for d in docs:
        print(d)
        print("---------------")

    context = "\n\n".join(docs)

    prompt = f"""
You are a helpful assistant.

Use ONLY the context below to answer the question.

Context:
{context}

Question:
{question}

Answer clearly using the context.
If the answer is not present, say:
"I could not find the answer in the documents."
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 300
            }
        }
    )

    answer = response.json()["response"]

    return jsonify({"answer": answer})


if __name__ == "__main__":
    app.run(port=8000, debug=True)