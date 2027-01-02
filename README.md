# 🧠 AI Learning Journal

> **Automated daily deep learning notes** — concepts, experiments & quizzes, generated with OpenRouter and pushed by GitHub Actions every day.

[![Update Journal](https://github.com/vineetm1204-m/ai-learning-journal/actions/workflows/daily_journal.yml/badge.svg)](https://github.com/vineetm1204-m/ai-learning-journal/actions/workflows/daily_journal.yml)


## 📊 Progress

```
Day 151 / ∞   Topics covered: 28/41
[████████████████████░░░░░░░░░░] 68%
🔥 Current streak: 4 days
```


## 📅 Latest Entry

**Day 151 — The Transformer architecture (Attention is All You Need)**
🗓️ January 02, 2027
📖 [Read entry →](journal/entries/day_151_the-transformer-architecture-(attention-.md)


## 📚 Recent Entries

| Day | Topic |
|-----|-------|
| 151 | [The Transformer Architecture Attention Is All You](journal/entries/day_151_the-transformer-architecture-attention-is-all-you.md) |
| 150 | [Attention Mechanisms Self Attention And Cross Att](journal/entries/day_150_attention-mechanisms-self-attention-and-cross-att.md) |
| 149 | [Sequence To Sequence Models And Encoder Decoder](journal/entries/day_149_sequence-to-sequence-models-and-encoder-decoder.md) |
| 148 | [Gated Recurrent Units Gru](journal/entries/day_148_gated-recurrent-units-gru.md) |
| 147 | [Long Short Term Memory Lstm Gates Explained](journal/entries/day_147_long-short-term-memory-lstm-gates-explained.md) |

[Browse all entries →](journal/entries/)


## 🗂️ Curriculum Overview

Topics span **Foundations → ANN → CNN → RNN → Transformers → Advanced**.
Each entry contains:

| Section | Details |
|---------|---------|
| 🧠 Concept | 200-word intuitive explanation |
| ✅ Key Points | 5 crisp bullets |
| 🏗️ Diagram | ASCII diagram or formula |
| 💡 Analogy | Real-world comparison |
| ⚠️ Mistakes | 3 common beginner traps |
| 🧪 Experiment | Runnable Python (PyTorch/NumPy) |
| 📚 Resources | 2 free links |
| 🧩 Quiz | 2 MCQs with hidden answers |


## 🚀 Run Experiments Locally

```bash
git clone https://github.com/vineetm1204-m/ai-learning-journal.git
cd ai-learning-journal
pip install torch numpy openai
python journal/experiments/day_001_*.py
```


## ⚙️ How It Works

```
GitHub Actions (cron: daily 6 AM UTC)
        │
        ▼
generate_entry.py
        │
        ├── OpenRouter → concept notes (JSON)
        ├── OpenRouter → experiment code (.py)
        ├── Builds Markdown entry
        ├── Updates README.md
        └── git commit & push
```


*Built with ❤️ by Vineet Mittal*
