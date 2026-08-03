# 📚 Study Buddy Chatbot

> A simple AI-based chatbot that helps students get instant answers 
> to their study-related queries using NLP techniques.
---
## 📌 Project Description
The **Study Buddy Chatbot** is a simple AI-based system that helps students by 
answering their study-related queries. It uses a predefined dataset of questions 
and answers and basic **Natural Language Processing (NLP)** techniques to provide 
relevant responses. The goal is to assist students in quick learning and revision.
---

## ⚙️ Steps Included
1. Data collection (Q&A format)
2. Data preprocessing
3. Building chatbot logic
4. Testing and evaluation
5. Output generation
---
## 🗂️ Dataset
- Custom dataset (CSV file)
- Contains questions and answers related to subjects like **Python, ML, OS, DBMS**
- Small and simple dataset suitable for beginner level
---
## 🎯 Extraction Goals
- Extract relevant answers from dataset
- Match user query with closest question
- Improve response accuracy
---
## 🌍 Real-Life Relevance
- Helps students get instant answers
- Saves time by avoiding manual searching
- Can be extended for educational platforms
---
## 🧩 Problem-Solving Steps
### 🔹 Preprocessing
- Convert text to lowercase
- Remove punctuation
- Tokenization (optional)
### 🔹 Null Handling
- Remove empty or missing values from dataset
### 🔹 Model Choice & Why
- **Basic Matching / TF-IDF**
- Chosen because it is simple and suitable for beginner-level chatbot
### 🔹 Metrics
- Accuracy of correct responses
- Matching similarity score

### 🔹 Data Split
| Split | Percentage |
|-------|-----------|
| Training | 80% |
| Testing  | 20% |

> Helps evaluate chatbot performance fairly.

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data loading and handling |
| Scikit-learn | TF-IDF vectorizer |
| NLTK | Optional tokenization |
| CSV | Dataset format |
---
## 🚀 How to Run
1. Clone the repository
```bash
git clone https://github.com/your-username/study-buddy-chatbot.git
```
2. Install dependencies
```bash
pip install pandas scikit-learn nltk
```
3. Run the chatbot
```bash
python chatbot.py
```
## 📄 License
This project is for academic purposes only.

---

## 📁 Project Structure# StuddyBuddy
