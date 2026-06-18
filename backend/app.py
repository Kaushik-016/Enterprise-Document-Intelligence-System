from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import os
from transformers import pipeline

from rag_pipeline import process_document, retrieve_relevant_chunks

load_dotenv()
app = Flask(__name__)
CORS(app)

# Load a free local LLM — runs on your laptop, no API key needed
# This downloads the model once (~250MB) and caches it
print("Loading local LLM model...")
llm = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_new_tokens=300,
    do_sample=False
)
print("Model loaded.")


@app.route('/upload', methods=['POST'])
def upload_document():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
        file.save(tmp.name)
        temp_path = tmp.name

    try:
        num_chunks = process_document(temp_path)
        return jsonify({
            "message": "Document processed successfully",
            "chunks_created": num_chunks
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(temp_path)


@app.route('/query', methods=['POST'])
def query_document():
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "No question provided"}), 400

    question = data['question']
    relevant_chunks = retrieve_relevant_chunks(question, top_k=3)

    if not relevant_chunks:
        return jsonify({"error": "No document uploaded yet."}), 400

    context = " ".join(relevant_chunks)

    # Prompt for flan-t5 — keep it short and direct
    prompt = f"Answer the question based only on this context.\nContext: {context}\nQuestion: {question}\nAnswer:"
    try:
        result = llm(prompt, return_full_text=False)
        answer = result[0]['generated_text'].strip()
        return jsonify({"answer": answer, "context_used": relevant_chunks}), 200
    except Exception as e:
        return jsonify({"error": f"LLM error: {str(e)}"}), 500


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "running"}), 200


if __name__ == '__main__':
    app.run(debug=True, port=5000)