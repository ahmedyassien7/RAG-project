import os
import re

import gradio as gr
import numpy as np
import faiss
import cohere
from sentence_transformers import SentenceTransformer

# Optional: if python-dotenv is installed, load a local .env file so the key
# can live there instead of in your shell. Does nothing when it is missing.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# =========================
# 1. Load Text Files and Split Them Into Chunks
# =========================
DATA_FOLDER = "data"

# A chunk keeps growing while it is shorter than this, and a block shorter
# than this joins the chunk before it, so a one-line note does not become its
# own embedding. Adding another block never pushes a chunk past MAX_CHUNK_CHARS.
MIN_CHUNK_CHARS = 200
MAX_CHUNK_CHARS = 1000

# How many chunks to retrieve for each question.
TOP_K = 5

# The first line of a file that names the game: "Game Name: The Last of Us".
# The colon is optional and a dash is accepted too, spaces are free, and the
# match is case-insensitive.
GAME_NAME_LINE = re.compile(r"^\s*game\s*name\s*[:\-\u2013\u2014]?\s*(.*)$", re.IGNORECASE)


def clean_game_name(value):
    """Tidy a game name: trim spaces and any colon or dash stuck to its ends."""
    return value.strip().strip(":\-\u2013\u2014").strip()


def game_name_for(text, file_name):
    """The game name of one file.

    The first "Game Name:" line wins. A file without that line falls back to
    its own file name, without the extension, with underscores read as spaces.
    """
    for line in text.splitlines():
        match = GAME_NAME_LINE.match(line)
        if not match:
            continue
        name = clean_game_name(match.group(1))
        if name:
            return name
        break  # a "Game Name:" line with nothing after it: use the fallback

    fallback = os.path.splitext(file_name)[0].replace("_", " ")
    return clean_game_name(fallback) or file_name


def chunk_text(text):
    """Split one file's text into chunks on blank lines.

    Every file with any content in it produces at least one chunk.
    """
    pieces = re.split(r"\n\s*\n", text)

    chunks = []
    for piece in pieces:
        # collapse the newlines and extra spaces inside one paragraph
        piece = " ".join(piece.split())
        if not piece:
            continue
        # a short block joins the chunk before it, and a short chunk keeps
        # growing, but never past MAX_CHUNK_CHARS
        if (chunks
                and (len(chunks[-1]) < MIN_CHUNK_CHARS or len(piece) < MIN_CHUNK_CHARS)
                and len(chunks[-1]) + len(piece) <= MAX_CHUNK_CHARS):
            chunks[-1] = chunks[-1] + " " + piece
        else:
            chunks.append(piece)

    if not chunks:
        # fallback: a file with no blank lines, or one tiny paragraph,
        # still has to produce a chunk
        whole = " ".join(text.split())
        if whole:
            chunks = [whole]

    return chunks


def label_chunk(chunk, game_name):
    """Put the game name in front of a chunk so it is never nameless.

    Retrieval and the model both read the chunk text, so the name travels
    with the passage. A chunk that already opens with it is left alone.
    """
    prefix = "Game: " + game_name
    if chunk.lower().startswith(prefix.lower()):
        return chunk
    return prefix + "\n" + chunk


chunks = []         # every chunk of every file, each one labelled with its game
chunk_sources = []  # chunk_sources[i] is the file name chunks[i] came from
chunk_games = []    # chunk_games[i] is the game name chunks[i] belongs to
file_names = []     # the .txt files that were actually read

if not os.path.isdir(DATA_FOLDER):
    raise ValueError(f"No '{DATA_FOLDER}' folder found next to app.py!")

for file in sorted(os.listdir(DATA_FOLDER)):
    if file.endswith(".txt"):
        with open(os.path.join(DATA_FOLDER, file), "r", encoding="utf-8") as f:
            text = f.read().strip()
            if text:
                file_names.append(file)
                game_name = game_name_for(text, file)
                for chunk in chunk_text(text):
                    chunks.append(label_chunk(chunk, game_name))
                    chunk_sources.append(file)
                    chunk_games.append(game_name)

if len(chunks) == 0:
    raise ValueError("No text files found in data folder!")

print(f"Loaded {len(file_names)} files -> {len(chunks)} chunks")

# =========================
# 2. Embedding Model
# =========================
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

chunk_embeddings = embedder.encode(
    chunks,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

# =========================
# 3. FAISS Index
# =========================
dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(chunk_embeddings)

print("FAISS index ready")

# =========================
# 4. Cohere Client
# =========================
# تأكد قبل التشغيل من وضع API key في environment:
# Windows: setx COHERE_KEY "your_api_key"
# Linux/Mac: export COHERE_KEY="your_api_key"
#
# The client is created on the first question instead of at startup, so
# importing this file (evaluate.py does that) never needs a key, and a
# missing key gives a readable message instead of a crash.
_client = None


def get_cohere_client():
    global _client
    if _client is None:
        api_key = os.environ.get("COHERE_KEY")
        if not api_key:
            raise RuntimeError(
                "COHERE_KEY is not set. Set it first: "
                'Windows: setx COHERE_KEY "your_api_key", '
                'Linux/Mac: export COHERE_KEY="your_api_key"'
            )
        _client = cohere.Client(api_key)
    return _client

# =========================
# 5. RAG Function
# =========================
def retrieve(question, k=TOP_K):
    """Return the positions of the k closest chunks."""
    # Embed the question
    q_embedding = embedder.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # never ask FAISS for more neighbours than the index holds
    k = min(k, len(chunks))
    if k <= 0:
        return []

    # Retrieve the top k relevant chunks
    _, indices = index.search(q_embedding, k=k)

    hits = []
    for i in indices[0]:
        i = int(i)
        if i < 0:
            # FAISS pads the result with -1 when it has fewer neighbours
            # than k, and -1 would point at the last chunk again
            continue
        hits.append(i)
    return hits


def sources_for(hits):
    """The file names behind the hits, in order, each one only once."""
    sources = []
    for i in hits:
        name = chunk_sources[i]
        if name not in sources:
            sources.append(name)
    return sources


def games_for(hits):
    """The game names behind the hits, in order, each one only once."""
    games = []
    for i in hits:
        name = chunk_games[i]
        if name not in games:
            games.append(name)
    return games


def answer_question(question):
    if not question.strip():
        return "Please ask a valid question.", ""

    hits = retrieve(question)
    if not hits:
        return "Nothing in the data folder matched this question.", ""

    # Build the context from the retrieved chunks
    context = "\n\n".join([chunks[i] for i in hits])

    # Build the prompt
    prompt = f"""
Answer the question using ONLY the following context.
If there are multiple items, list them all clearly.

{context}

Question:
{question}
"""

    # Call Cohere LLM (latest version)
    try:
        response = get_cohere_client().chat(
            model="command-a-03-2025",
            message=prompt
        )
    except RuntimeError as error:
        # the only RuntimeError here is the missing key, which is worth
        # showing in the answer box instead of crashing the app
        return str(error), ""

    # Latest Cohere response text, plus the games the answer came from
    sources = "\n".join(["- " + name for name in games_for(hits)])
    return response.text, sources

# =========================
# 6. Gradio UI
# =========================
if __name__ == "__main__":
    gr.Interface(
        fn=answer_question,
        inputs=gr.Textbox(label="Ask about a game", lines=2),
        outputs=[
            gr.Textbox(label="Answer", lines=25, max_lines=50, interactive=False),
            gr.Textbox(label="Sources", lines=8, max_lines=20, interactive=False),
        ],
        title="Game Information RAG Assistant",
        description="Ask questions about games. Answers are generated only from the text files."
    ).launch()
