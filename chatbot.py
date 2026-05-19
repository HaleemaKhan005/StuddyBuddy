
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWN_DOMAINS = [
    "python", "sql", "java", "cpp", "c++", "flask", "fastapi",
    "postman", "assembly", "x86", "vscode", "pycharm", "database",
    "machine learning", "ai", "programming", "code", "function",
    "loop", "variable", "api", "query", "install"
]
def is_out_of_domain(question):
    """Check if question has any known domain keywords"""
    question_lower = question.lower()
    for keyword in KNOWN_DOMAINS:
        if keyword in question_lower:
            return False  # It's related to our domain
    return True  # Completely out of domain

def load_dataset(filepath="dataset.csv"):
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded successfully! Total records: {len(df)}")
    return df

def train_model(df):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df["question"])
    print("[INFO] TF-IDF model trained successfully!")
    return vectorizer, tfidf_matrix

def get_answer(user_question, df, vectorizer, tfidf_matrix, threshold=0.5):

    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, tfidf_matrix)
    best_index = similarities.argmax()
    best_score = similarities[0][best_index]
    if best_score < threshold:
        if is_out_of_domain(user_question):
            return {
                "matched_question" : "Out of domain",
                "answer"           : "I am Study Buddy — a programming assistant. "
                                     "I can only help with Python, Java, C++, SQL, Flask, Postman, VS Code, Assembly, "
                                     "and AI. Your question seems outside my domain.",
                "topic"            : "Out of Domain",
                "confidence_score" : round(float(best_score), 2)
            }
        else:
            return {
                "matched_question" : "No match found",
                "answer"           : "I understand you are asking about programming but I don't have that specific answer "
                                     "yet. Try asking about: Python, Java, C++, SQL, Flask, FastAPI, Postman, Assembly, "
                                     "or VS Code.",
                "topic"            : "Unknown",
                "confidence_score" : round(float(best_score), 2)
            }
    return {
        "matched_question" : df["question"][best_index],
        "answer"           : df["answer"][best_index],
        "topic"            : df["topic_category"][best_index],
        "confidence_score" : round(float(best_score), 2)
    }

if __name__ == "__main__":
    df             = load_dataset("question,answer.csv")
    vectorizer, matrix = train_model(df)

    test_questions = [
        "What is Python?",
        "How do I take input?",
        "What is machine learning?",
        "Tell me about SQL joins",
    ]

    print("\n" + "="*55)
    print("       STUDY BUDDY — Quick Test")
    print("="*55)

    for q in test_questions:
        result = get_answer(q, df, vectorizer, matrix)
        print(f"\nStudent Question : {q}")
        print(f"Matched Question : {result['matched_question']}")
        print(f"Answer           : {result['answer']}")
        print(f"Topic            : {result['topic']}")
        print(f"Confidence Score : {result['confidence_score']}")
        print("-"*55)