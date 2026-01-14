import pandas as pd

from .config import OUTPUT_QA_FILE
from .qa_extractor import emails_to_qa_rows


def main():
    EMAIL_LIMIT_PER_RUN = 50  # adjust as needed

    print("Reading emails and generating Q/A pairs using Groq...")
    rows = emails_to_qa_rows(limit=EMAIL_LIMIT_PER_RUN)

    if not rows:
        print("No Q/A pairs were generated.")
        return

    # Convert to DataFrame
    df = pd.DataFrame(rows)

    # KEEP ONLY question + answer
    df = df[["question", "answer"]]

    # Ensure output directory exists
    OUTPUT_QA_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save final clean dataset
    df.to_excel(OUTPUT_QA_FILE, index=False)

    print(f"Saved {len(df)} Q/A rows to: {OUTPUT_QA_FILE}")
    print("Output columns: question, answer")


if __name__ == "__main__":
    main()

