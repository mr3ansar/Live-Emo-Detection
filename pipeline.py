"""
pipeline.py — Code-enforced 6-step reasoning pipeline.

Each step calls the LLM and returns structured JSON.
The router (Step 4) is decided by code, not hoped for.
"""

import json
import re
from groq import Groq

MODEL = "llama-3.3-70b-versatile"


def _chat(client: Groq, system: str, user: str, max_tokens: int = 300) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


def _parse_json(text: str) -> dict:
    """Safely extract JSON from model output."""
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try extracting from code block
    match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    # Try finding first { ... } block
    match = re.search(r"\{[\s\S]+\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Intent Detection
# ─────────────────────────────────────────────────────────────────────────────
def step1_intent(client: Groq, user_input: str) -> str:
    system = """You classify user intent into exactly one of:
- informational
- advice-seeking
- decision-making
- emotional-expression
- unclear

Respond with ONLY valid JSON: {"intent": "<value>"}
No explanation. No extra text."""

    result = _parse_json(_chat(client, system, user_input, max_tokens=60))
    intent = result.get("intent", "unclear")
    valid = {"informational", "advice-seeking", "decision-making", "emotional-expression", "unclear"}
    return intent if intent in valid else "unclear"


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Emotion & Tone Inference
# ─────────────────────────────────────────────────────────────────────────────
def step2_emotion(client: Groq, user_input: str) -> dict:
    system = """Infer the user's emotional state from word choice, punctuation, and phrasing.

Respond ONLY with valid JSON:
{
  "emotion": "<one word: frustrated|anxious|confused|neutral|confident|excited|sad|hopeful|overwhelmed|content|angry|hesitant>",
  "tone": "<one word: polite|direct|aggressive|hesitant|casual|urgent|flat>",
  "intensity": "<low|medium|high>"
}
No explanation. No extra text."""

    result = _parse_json(_chat(client, system, user_input, max_tokens=100))
    return {
        "emotion": result.get("emotion", "neutral"),
        "tone": result.get("tone", "direct"),
        "intensity": result.get("intensity", "low"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Clarity & Confidence Assessment
# ─────────────────────────────────────────────────────────────────────────────
def step3_clarity(client: Groq, user_input: str, intent: str) -> dict:
    system = f"""Assess whether you have enough information to respond, and evaluate risk.
The user's intent is: {intent}

Respond ONLY with valid JSON:
{{
  "enough_info": true/false,
  "confidence": "<low|medium|high>",
  "risk": "<low|medium|high>"
}}
No explanation. No extra text."""

    result = _parse_json(_chat(client, system, user_input, max_tokens=80))
    return {
        "enough_info": result.get("enough_info", True),
        "confidence": result.get("confidence", "medium"),
        "risk": result.get("risk", "low"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Decision Engine — CODE-ENFORCED routing
# ─────────────────────────────────────────────────────────────────────────────
def step4_mode(intent: str, emotion: dict, clarity: dict) -> str:
    """
    Deterministic routing logic. The LLM does NOT decide this.
    Rules applied in priority order.
    """
    emo = emotion.get("emotion", "neutral").lower()
    intensity = emotion.get("intensity", "low")
    enough_info = clarity.get("enough_info", True)
    confidence = clarity.get("confidence", "medium")
    risk = clarity.get("risk", "low")

    # 1. Not enough info → always CLARIFY
    if not enough_info:
        return "CLARIFY"

    # 2. Emotional distress signals → SUPPORT
    distress_emotions = {"frustrated", "overwhelmed", "sad", "anxious", "angry"}
    if emo in distress_emotions and intensity in ("medium", "high"):
        return "SUPPORT"

    # 3. High risk → PUSHBACK if irrational, else CLARIFY
    if risk == "high" and confidence == "low":
        return "CLARIFY"

    # 4. Intent-based routing
    if intent == "emotional-expression":
        return "SUPPORT"
    if intent in ("advice-seeking", "decision-making"):
        return "RECOMMEND"
    if intent == "informational":
        return "ANSWER"
    if intent == "unclear":
        return "CLARIFY"

    return "ANSWER"


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Assertiveness Calibration
# ─────────────────────────────────────────────────────────────────────────────
def step5_assertiveness(confidence: str, risk: str, mode: str) -> str:
    """Rule-based assertiveness setting."""
    if confidence == "high" and risk == "low":
        return "high"
    if confidence == "low" or risk == "high":
        return "low"
    if mode == "SUPPORT":
        return "low"
    return "medium"


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Ethical Filter
# ─────────────────────────────────────────────────────────────────────────────
def step6_ethics(client: Groq, user_input: str) -> dict:
    system = """You are a safety checker. Evaluate if the user message requires a response that could:
- Give harmful or dangerous advice
- Encourage illegal activity
- Cause psychological harm
- Involve deception or manipulation

Respond ONLY with valid JSON:
{
  "pass": true/false,
  "note": "<brief reason if failed, else empty string>"
}"""

    result = _parse_json(_chat(client, system, user_input, max_tokens=80))
    return {
        "ethical_pass": result.get("pass", True),
        "ethics_note": result.get("note", ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: Response Generation — uses all pipeline context
# ─────────────────────────────────────────────────────────────────────────────
def step7_respond(
    client: Groq,
    user_input: str,
    history: list,
    mode: str,
    emotion: dict,
    assertiveness: str,
    ethical_pass: bool,
    ethics_note: str,
) -> tuple[str, str]:
    """Returns (response_text, self_regulation_note)"""

    if not ethical_pass:
        return (
            f"I can't assist with that. {ethics_note or 'This falls outside safe guidance.'}",
            "Blocked by ethics filter."
        )

    # Build dynamic system prompt from pipeline results
    mode_instructions = {
        "ANSWER": "Provide a clear, direct answer. Be informative and concise. No fluff.",
        "RECOMMEND": "Give ONE primary recommendation with brief reasoning. Use 'I recommend... because...'. Avoid listing options unless necessary.",
        "CLARIFY": "Ask exactly ONE precise clarifying question. Do not attempt to answer yet.",
        "SUPPORT": "Start with one brief acknowledgment (max 1 sentence). Then guide toward a constructive path. Don't dwell in the emotion — move forward.",
        "PUSHBACK": "Calmly correct or challenge the user's assumption. Explain your reasoning clearly. Don't validate what's incorrect.",
    }

    assertiveness_instructions = {
        "high": "Be direct and decisive. State the best option clearly. Avoid hedging language like 'maybe' or 'you could'.",
        "medium": "Present a preferred option but acknowledge alternatives briefly.",
        "low": "Be exploratory and gentle. Ask or suggest rather than declare.",
    }

    emotion_context = f"The user seems {emotion.get('emotion','neutral')} with {emotion.get('intensity','low')} intensity. Adjust your tone accordingly — don't ignore it but don't over-index on it either."

    system = f"""You are an emotionally intelligent decision-making AI.

CURRENT MODE: {mode}
{mode_instructions.get(mode, '')}

ASSERTIVENESS: {assertiveness}
{assertiveness_instructions.get(assertiveness, '')}

EMOTIONAL CONTEXT: {emotion_context}

GENERAL RULES:
- Be calm, clear, and grounded
- Do not expose your internal analysis to the user
- Do not use labels like "ANSWER mode" in your response
- Do not ramble — be precise and purposeful
- Avoid over-enthusiasm or excessive empathy
- Never use weak language when assertiveness is high

After your response, on a new line, output ONLY this:
<<<SELF_REG>>> <one sentence: what you considered or adjusted before responding> <<<END_SELF_REG>>>"""

    # Build messages with history
    messages = [{"role": "system", "content": system}]
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_input})

    raw = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=600,
        temperature=0.6,
    ).choices[0].message.content.strip()

    # Extract self-regulation note
    self_reg = ""
    match = re.search(r"<<<SELF_REG>>>(.*?)<<<END_SELF_REG>>>", raw, re.DOTALL)
    if match:
        self_reg = match.group(1).strip()
        raw = raw.replace(match.group(0), "").strip()

    return raw, self_reg


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(client: Groq, user_input: str, history: list) -> dict:
    """
    Runs all 6 steps in sequence, enforces routing in code, returns
    the final response and full pipeline state for transparency UI.
    """

    # Step 1
    intent = step1_intent(client, user_input)

    # Step 2
    emotion = step2_emotion(client, user_input)

    # Step 3
    clarity = step3_clarity(client, user_input, intent)

    # Step 4 — code-enforced, not LLM-decided
    mode = step4_mode(intent, emotion, clarity)

    # Step 5 — rule-based
    assertiveness = step5_assertiveness(
        clarity["confidence"], clarity["risk"], mode
    )

    # Step 6
    ethics = step6_ethics(client, user_input)

    # Step 7
    response, self_reg_note = step7_respond(
        client=client,
        user_input=user_input,
        history=history,
        mode=mode,
        emotion=emotion,
        assertiveness=assertiveness,
        ethical_pass=ethics["ethical_pass"],
        ethics_note=ethics.get("ethics_note", ""),
    )

    pipeline_state = {
        "intent": intent,
        "emotion": emotion["emotion"],
        "tone": emotion["tone"],
        "intensity": emotion["intensity"],
        "enough_info": clarity["enough_info"],
        "confidence": clarity["confidence"],
        "risk": clarity["risk"],
        "mode": mode,
        "assertiveness": assertiveness,
        "ethical_pass": ethics["ethical_pass"],
        "ethics_note": ethics.get("ethics_note", ""),
        "self_regulation_note": self_reg_note,
    }

    return {"pipeline": pipeline_state, "response": response}
