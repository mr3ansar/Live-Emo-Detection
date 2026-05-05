# 🧠 EmoAgent — Emotionally Intelligent Decision-Making AI

A Streamlit app powered by Groq (llama-3.3-70b-versatile) with a **code-enforced 6-step reasoning pipeline**.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

## How to use

1. Open the app in your browser (default: http://localhost:8501)
2. Enter your **Groq API key** in the sidebar (get one free at https://console.groq.com)
3. Start chatting — the full pipeline breakdown appears in the sidebar after each message

## Pipeline Architecture

Each user message goes through 6 enforced steps before a response is generated:

| Step | What it does | How it works |
|------|-------------|--------------|
| 1 · Intent | Classifies what the user wants | LLM → JSON |
| 2 · Emotion | Infers emotion, tone, intensity | LLM → JSON |
| 3 · Clarity | Assesses confidence & risk | LLM → JSON |
| 4 · Mode | Routes to ANSWER / RECOMMEND / CLARIFY / SUPPORT / PUSHBACK | **Deterministic code** |
| 5 · Assertiveness | Sets response tone level | **Rule-based** |
| 6 · Ethics | Safety check before responding | LLM → JSON |
| 7 · Response | Generates final response with all context | LLM |

> **Key design principle:** Step 4 (the most critical routing decision) is enforced by code logic — not left to the LLM to "hope for". This fixes the main architectural weakness of pure prompt-based agents.

## Project Structure

```
agent/
├── app.py           # Streamlit UI + session state
├── pipeline.py      # All 6 pipeline steps
├── requirements.txt
└── README.md
```

## Features

- 🔍 Full pipeline transparency in sidebar
- 📈 Emotion trend tracker across conversation turns  
- 🔄 Conversation memory (last 6 turns passed to LLM)
- ⚖️ Ethics filter with hard block on harmful content
- 🎯 Code-enforced routing (not prompt-engineered guessing)
