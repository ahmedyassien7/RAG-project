"""Measure retrieval: how often the right file lands in the top k chunks.

Run it from the project folder, next to app.py and the data folder:

    python evaluate.py
    python evaluate.py --questions questions.csv --k 5

It reuses the loader, the embedder, the FAISS index and retrieve() from
app.py, so it measures exactly the retrieval the app uses. It never calls
Cohere, so it costs nothing and needs no API key.

The CSV needs a header row with question and expected_file:

    question,expected_file
    Which game has zombies?,zombies.txt

expected_file is the file name inside data/ (the folder path is ignored, and
upper/lower case does not matter).
"""

import argparse
import csv
import os
import sys

try:
    import app
except ValueError as error:
    # app.py raises this when the data folder is missing or holds no text
    sys.exit(f"Could not load the data: {error}")

QUESTIONS_FILE = "questions.csv"
TOP_K = 5


def load_questions(path):
    """Read the CSV into a list of (line number, question, expected_file)."""
    if not os.path.exists(path):
        sys.exit(f"Questions file not found: {path}")

    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            sys.exit(f"{path} is empty. It needs a header row: question,expected_file")

        # accept any capitalisation or stray spaces in the header
        columns = {}
        for name in reader.fieldnames:
            if name:
                columns[name.strip().lower()] = name

        if "question" not in columns:
            sys.exit(f"{path} has no 'question' column. Header must be: question,expected_file")
        if "expected_file" not in columns:
            sys.exit(f"{path} has no 'expected_file' column. Header must be: question,expected_file")

        # the line number is only used in messages, so a broken row is easy to find
        for line_number, raw in enumerate(reader, start=2):
            question = (raw.get(columns["question"]) or "").strip()
            expected = (raw.get(columns["expected_file"]) or "").strip()
            if not question and not expected:
                continue  # blank line in the CSV
            rows.append((line_number, question, expected))
    return rows


def file_name(value):
    """The bare file name from a value that may include a folder path."""
    return value.replace("\\", "/").split("/")[-1].strip().lower()


def short(text, width):
    """Cut a long value down to fit a column, with an ellipsis."""
    if len(text) <= width:
        return text
    return text[:width - 3] + "..."


def main():
    parser = argparse.ArgumentParser(description="Top-k retrieval hit rate for the game RAG assistant.")
    parser.add_argument("--questions", default=QUESTIONS_FILE,
                        help=f"questions CSV to score (default: {QUESTIONS_FILE})")
    parser.add_argument("--k", type=int, default=TOP_K,
                        help=f"how many chunks to retrieve per question (default: {TOP_K})")
    args = parser.parse_args()

    if args.k < 1:
        sys.exit("--k must be 1 or more")

    rows = load_questions(args.questions)
    if not rows:
        sys.exit(f"No questions found in {args.questions}")

    print(f"Index: {len(app.file_names)} files -> {len(app.chunks)} chunks")
    print(f"Questions: {len(rows)} rows from {args.questions}")
    print(f"Retrieving top {args.k} chunks per question")
    print()

    # a placeholder or a typo in expected_file would silently score as a fail
    known = {name.strip().lower() for name in app.file_names}
    missing = []
    for _, _, expected in rows:
        wanted = file_name(expected)
        if wanted and wanted not in known and expected not in missing:
            missing.append(expected)
    if missing:
        print("Warning: these expected_file values are not in the data folder:")
        for expected in missing:
            print(f"  - {expected}")
        print()

    scored = []   # (question, expected_file, rank or None, retrieved files)
    skipped = 0
    for line_number, question, expected in rows:
        if not question:
            print(f"line {line_number}: skipped, the question is empty")
            skipped += 1
            continue
        if not expected:
            print(f"line {line_number}: skipped, expected_file is empty")
            skipped += 1
            continue

        hits = app.retrieve(question, k=args.k)
        retrieved = app.sources_for(hits)

        wanted = file_name(expected)
        rank = None
        for position, name in enumerate(retrieved, start=1):
            if name.strip().lower() == wanted:
                rank = position
                break

        scored.append((question, expected, rank, retrieved))

    if not scored:
        sys.exit("Nothing to score: every row was skipped.")

    passed = sum(1 for row in scored if row[2] is not None)
    total = len(scored)

    question_width = max(len("question"), *(len(row[0]) for row in scored))
    question_width = min(question_width, 60)
    expected_width = max(len("expected_file"), *(len(row[1]) for row in scored))
    expected_width = min(expected_width, 30)

    header = (f"{'question':<{question_width}}  {'expected_file':<{expected_width}}  "
              f"{'result':<6}  {'rank':<4}  retrieved files")
    print(header)
    print("-" * len(header))
    for question, expected, rank, retrieved in scored:
        print(f"{short(question, question_width):<{question_width}}  "
              f"{short(expected, expected_width):<{expected_width}}  "
              f"{'PASS' if rank is not None else 'FAIL':<6}  "
              f"{str(rank) if rank is not None else '-':<4}  "
              f"{short(', '.join(retrieved), 60) if retrieved else '(nothing retrieved)'}")

    misses = [row for row in scored if row[2] is None]
    if misses:
        print()
        print("Misses, with everything that was retrieved:")
        for question, expected, _, retrieved in misses:
            print(f"  {question}")
            print(f"    expected: {expected}")
            print(f"    got:      {', '.join(retrieved) if retrieved else '(nothing retrieved)'}")

    print()
    print(f"Top-{args.k} hit rate: {passed}/{total} = {100.0 * passed / total:.1f}%")
    if skipped:
        print(f"Rows skipped: {skipped}")
    if missing:
        print("The hit rate above is meaningless until the expected_file values are real file names.")


if __name__ == "__main__":
    main()
