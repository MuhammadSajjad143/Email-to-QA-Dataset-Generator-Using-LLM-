from __future__ import annotations

import json
import re
from typing import List, Dict, Any

import pandas as pd

from .config import EMAILS_FILE, groq_client, GROQ_MODEL


def extract_subject_from_email(email_text: str) -> str:
    if not email_text:
        return ""

    lines = email_text.splitlines()
    subject = ""

    for i, line in enumerate(lines):
        if line.strip().lower().startswith("subject:"):
            after = line[len("Subject:"):].strip()
            if after:
                subject = after
            else:
                for j in range(i + 1, len(lines)):
                    if lines[j].strip():
                        subject = lines[j].strip()
                        break
            break

    return subject


def build_llm_prompt(email_text: str) -> str:
    return (
        "You are an assistant that reads email messages related to university, "
        "teaching assistants (TA), lab demonstrators (LD), courses, and student queries.\n\n"
        "Extract one or more useful question-and-answer pairs that could be added to a FAQ dataset.\n\n"
        "Rules:\n"
        "1. Identify the main question or issue in the email.\n"
        "2. Rewrite it as a clean, simple question.\n"
        "3. Provide a short, helpful answer.\n"
        "4. If the email contains no useful information, return [].\n"
        "5. Do NOT invent policies.\n"
        "6. Return ONLY valid JSON (a list of objects).\n\n"
        "Output format:\n"
        "[ {\"question\": \"...\", \"answer\": \"...\"} ]\n\n"
        f"Email text:\n\n{email_text}"
    )


def call_llm_for_email(email_text: str) -> List[Dict[str, str]]:
    prompt = build_llm_prompt(email_text)

    chat_completion = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You transform emails into clean question-answer pairs. "
                    "Always return VALID JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    raw = chat_completion.choices[0].message.content.strip()

    # Try direct JSON parsing
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            cleaned = []
            for item in data:
                if isinstance(item, dict):
                    q = item.get("question", "").strip()
                    a = item.get("answer", "").strip()
                    if q and a:
                        cleaned.append({"question": q, "answer": a})
            return cleaned
    except json.JSONDecodeError:
        pass

    # Try regex fallback
    try:
        json_str = re.search(r"\[.*\]", raw, re.DOTALL)
        if json_str:
            data = json.loads(json_str.group(0))
            cleaned = []
            for item in data:
                if isinstance(item, dict):
                    q = item.get("question", "").strip()
                    a = item.get("answer", "").strip()
                    if q and a:
                        cleaned.append({"question": q, "answer": a})
            return cleaned
    except Exception:
        pass

    return []


def emails_to_qa_rows(limit: int | None = None) -> List[Dict[str, Any]]:
    """
    Convert emails into Q/A rows with LIVE progress printing.
    """
    if not EMAILS_FILE.exists():
        raise FileNotFoundError(f"Emails file not found at {EMAILS_FILE}")

    df = pd.read_excel(EMAILS_FILE)

    if df.empty:
        raise ValueError("Emails dataset is empty.")

    rows: List[Dict[str, Any]] = []

    total = len(df) if limit is None else min(limit, len(df))
    text_col = df.columns[-1]

    print(f"\nTotal emails to process: {total}\n")

    for idx, row in df.iterrows():
        if limit is not None and idx >= limit:
            break

        # Progress percentage
        progress = int(((idx + 1) / total) * 100)
        print(f"Processing emails: {progress}% ({idx + 1}/{total})", end="\r")

        email_text = str(row[text_col]) if not pd.isna(row[text_col]) else ""
        if not email_text.strip():
            continue

        subject = extract_subject_from_email(email_text)

        qa_list = call_llm_for_email(email_text)

        for qa in qa_list:
            rows.append(
                {
                    "question": qa["question"],
                    "answer": qa["answer"],
                    "subject": subject,
                    "email_row_index": int(idx),
                }
            )

    print("\n\nProcessing complete!\n")
    return rows

