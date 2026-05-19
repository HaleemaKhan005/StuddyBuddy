# ============================================================
#   analysis.py  —  Dataset Analysis & Plots
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("question,answer.csv")


# ── EDA: Basic Info ──────────────────────────────────────────
def show_basic_info():
    print("=" * 50)
    print("      STUDY BUDDY — Dataset Analysis")
    print("=" * 50)
    print(f"\nTotal Rows    : {df.shape[0]}")
    print(f"Total Columns : {df.shape[1]}")
    print("\nColumn Names  :", df.columns.tolist())
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nTopic Distribution:\n", df["topic_category"].value_counts())
    print("\nQuestion Types:\n", df["question_type"].value_counts())
    print("\nReadability Score Stats:\n", df["readability_score"].describe())


# ── Plot 1: Bar Chart — Questions per Topic ───────────────────
def plot_topic_distribution():
    topic_counts = df["topic_category"].value_counts()
    plt.figure(figsize=(8, 5))
    plt.bar(topic_counts.index, topic_counts.values, color="steelblue", edgecolor="black")
    plt.title("Questions per Topic Category")
    plt.xlabel("Topic")
    plt.ylabel("Count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("plot1_topics.png")
    plt.show()
    print("Saved: plot1_topics.png")


# ── Plot 2: Pie Chart — Question Types ───────────────────────
def plot_question_types():
    type_counts = df["question_type"].value_counts()
    plt.figure(figsize=(6, 6))
    plt.pie(type_counts.values, labels=type_counts.index,
            autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"],
            startangle=140)
    plt.title("Question Type Distribution (What vs How)")
    plt.tight_layout()
    plt.savefig("plot2_question_types.png")
    plt.show()
    print("Saved: plot2_question_types.png")


# ── Plot 3: Histogram — Readability Scores ────────────────────
def plot_readability():
    plt.figure(figsize=(8, 5))
    plt.hist(df["readability_score"], bins=8, color="mediumseagreen", edgecolor="black")
    plt.title("Readability Score Distribution")
    plt.xlabel("Readability Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("plot3_readability.png")
    plt.show()
    print("Saved: plot3_readability.png")


# ── Plot 4: Scatter — Question Length vs Answer Length ────────
def plot_lengths():
    plt.figure(figsize=(8, 5))
    plt.scatter(df["question_length"], df["answer_length"],
                color="tomato", edgecolor="black", s=80, alpha=0.7)
    plt.title("Question Length vs Answer Length")
    plt.xlabel("Question Length (words)")
    plt.ylabel("Answer Length (words)")
    plt.tight_layout()
    plt.savefig("plot4_lengths.png")
    plt.show()
    print("Saved: plot4_lengths.png")


# ── Run All ───────────────────────────────────────────────────
if __name__ == "__main__":
    show_basic_info()
    plot_topic_distribution()
    plot_question_types()
    plot_readability()
    plot_lengths()
    print("\nAll plots saved!")