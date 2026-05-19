# ============================================================
#   app.py  —  Study Buddy Chatbot API + Frontend Server
# ============================================================

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from chatbot import load_dataset, train_model, get_answer
app = Flask(__name__)
CORS(app)

# Load Dataset & Train Model ONCE when server starts
df = load_dataset("question,answer.csv")
vectorizer, tfidf_matrix = train_model(df)


# ─────────────────────────────────────────────────────────────
# ROUTE 1: Home — GET /
# This now serves your HTML frontend instead of JSON
# Open http://127.0.0.1:5000 in browser to see the chatbot UI
# ─────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")   # serves templates/index.html


# ─────────────────────────────────────────────────────────────
# ROUTE 2: Ask — POST /ask
# Called by the frontend JavaScript automatically
# ─────────────────────────────────────────────────────────────
@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()

    if not data or "question" not in data:
        return jsonify({"error": "Please send JSON with a 'question' key."}), 400

    user_question = data["question"]

    if user_question.strip() == "":
        return jsonify({"error": "Question cannot be empty."}), 400

    result = get_answer(user_question, df, vectorizer, tfidf_matrix)

    return jsonify({
        "answer": result["answer"]
    })


# ─────────────────────────────────────────────────────────────
# ROUTE 3: Topics — GET /topics
# ─────────────────────────────────────────────────────────────
@app.route("/topics", methods=["GET"])
def topics():
    return jsonify({
        "total_topics" : len(df["topic_category"].unique()),
        "topics"       : df["topic_category"].unique().tolist()
    })


# ─────────────────────────────────────────────────────────────
# ROUTE 4: Info — GET /info
# ─────────────────────────────────────────────────────────────
@app.route("/info", methods=["GET"])
def info():
    return jsonify({
        "total_questions"   : len(df),
        "topics_covered"    : df["topic_category"].unique().tolist(),
        "question_types"    : df["question_type"].unique().tolist(),
        "avg_readability"   : round(df["readability_score"].mean(), 2),
        "avg_answer_length" : round(df["answer_length"].mean(), 2)
    })


# ─────────────────────────────────────────────────────────────
# Start Server
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Server starting at http://127.0.0.1:5000")
    app.run(debug=True)









