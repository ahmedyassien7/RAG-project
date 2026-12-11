# Game Information RAG Assistant

A small retrieval-augmented generation (RAG) app that answers questions about video games. It splits a local folder of text files into chunks, searches those chunks for the passages most related to the question, then asks a large language model to answer using only those passages. The answer comes with the names of the files it was built from. The interface is a Gradio web app.

I built it to work through the full RAG loop myself: loading and chunking documents, embedding them, building a vector index, retrieving, writing a grounded prompt, generating an answer, and measuring how well the retrieval does.

## Project Overview

The app runs in the browser with a single text box. You type a question such as "top 3 games and their genre and story", and it returns a written answer built from the game information stored in the `data` folder, with the source file names listed underneath.

The whole pipeline is in one script. Chunks are embedded once at startup, the question is embedded at query time, and the five closest chunks are sent to the model as context. `evaluate.py` reuses the same loader and the same retrieval function to score the search against a set of questions whose answers I know.

## How It Works

1. **Load and chunk.** Every `.txt` file in the `data` folder is read. Empty files are skipped. Each file is split into chunks on blank lines, so every paragraph block starts a chunk. A short block joins the chunk before it, and a chunk keeps growing while it is still short, so a one-line note does not become its own embedding. Adding another block never pushes a chunk past 1000 characters. If a file has no blank lines, or only one short paragraph, the whole file becomes a single chunk. Every file with content produces at least one chunk. If the folder is missing or holds no text files, the app stops with an error.
2. **Embed.** Each chunk is encoded once at startup with the `sentence-transformers/all-MiniLM-L6-v2` model. Embeddings are normalized and stored as `float32`.
3. **Index.** The chunk vectors go into a FAISS `IndexFlatL2` index, which does exact nearest-neighbour search. `chunk_sources` keeps the file name for every chunk, in the same order as the index.
4. **Retrieve.** The question is encoded with the same model and searched against the index. The top 5 chunks are returned. The search asks for `min(5, number of chunks)`, so a small dataset does not break it, and any `-1` index FAISS returns for a missing neighbour is dropped instead of pointing at the last chunk again.
5. **Prompt.** The retrieved chunks are joined into one context block, with the instruction to answer using only that context and to list all items when there are several.
6. **Generate.** The prompt is sent to Cohere's `command-a-03-2025` model through `co.chat`.
7. **Show sources.** The answer goes in the first output box and the unique file names behind the retrieved chunks go in the second one, so any answer can be checked against the file it came from.

Because the embeddings are normalized, ranking by L2 distance gives the same order as ranking by cosine similarity.

## Architecture

```text
data/*.txt
   |
   v
chunk_text()  ->  chunks + chunk_sources (chunk -> file name)
   |
   v
sentence-transformers/all-MiniLM-L6-v2  ->  embeddings (float32, normalized)
   |
   v
FAISS IndexFlatL2

question  ->  same embedder  ->  top-5 chunk search  ->  prompt (context + question)
                                                          |
                                                          v
                                            Cohere command-a-03-2025 (co.chat)
                                                          |
                                            answer + source file names
                                                          |
                                                          v
                                                Gradio (two output boxes)

evaluate.py  ->  questions.csv  ->  same retrieve()  ->  top-5 hit rate
```

The retrieval and generation steps are separate, so the retrieved chunks can be inspected independently of the model's answer. `evaluate.py` uses that split: it scores retrieval only, and never calls the model.

## Tools & Technologies

- Python
- Gradio (web interface)
- sentence-transformers, `all-MiniLM-L6-v2` (embeddings)
- FAISS, `IndexFlatL2` (vector index and similarity search)
- Cohere API, `command-a-03-2025` (answer generation)
- NumPy
- python-dotenv (optional, lets the key live in a `.env` file)

Pinned versions are in `requirements.txt`.

## The Data

I collected the game information myself and stored it as plain `.txt` files in a `data` folder. One file per game is the simplest way to use it, but nothing depends on that: the app reads every `.txt` file and chunks each one on blank lines. Adding to the dataset means adding a file.

Paragraph breaks matter. Two blocks of text separated by a blank line usually start two chunks, but a short block joins the chunk next to it and a chunk stops growing at 1000 characters. A file written as one long block of text becomes a single chunk, which puts the app back to the old "one embedding per file" behaviour for that file.

The dataset is my own notes, not a public or scraped corpus. It covers a limited number of games, and the details in it are only as complete and accurate as what I wrote down.

## How to Run

**1. Install the dependencies**

```bash
pip install -r requirements.txt
```

**2. Add your data**

Create a `data` folder next to `app.py` and put your `.txt` files in it. The app will not start if the folder is missing or empty.

**3. Set your Cohere API key**

The script reads the key from an environment variable named `COHERE_KEY`. The key is never written in the code. There are two ways to set it.

Copy `.env.example` to `.env` and put the real key after the equals sign. `app.py` loads `.env` automatically when `python-dotenv` is installed:

```bash
cp .env.example .env
```

On Windows the same step is `copy .env.example .env`.

Or set the variable in your shell:

Windows:

```bat
setx COHERE_KEY "your_api_key"
```

Linux / macOS:

```bash
export COHERE_KEY="your_api_key"
```

If the key is missing, the app says so in the answer box instead of crashing at startup.

**4. Start the app**

```bash
python app.py
```

Gradio prints a local URL. Open it and type a question. The answer appears in the first box and the source file names in the second.

## Measuring Retrieval

`evaluate.py` answers one question: when I ask something I know the answer to, does the file that holds the answer show up in the top 5 chunks? It loads the data and the index the same way the app does and calls the same `retrieve()` function, so the number it prints describes the app's real search. It does not call Cohere, so it needs no API key and costs nothing.

**1. Fill in `questions.csv`**

The file ships with 18 example questions and a placeholder in every `expected_file` cell:

```csv
question,expected_file
Which game has zombies?,YOUR_FILE_1.txt
```

Replace `YOUR_FILE_1.txt` with the real file name from your `data` folder, for example `zombie_game.txt`. Write the file name only; the folder path is ignored and upper or lower case does not matter. Rewrite the questions too: they are generic on purpose, and they only measure something once they match your own notes.

`evaluate.py` warns you about any `expected_file` value that is not in the `data` folder, so a half-filled CSV is easy to spot. Until those values are real file names the hit rate means nothing.

**2. Run it**

```bash
python evaluate.py
```

Options:

```bash
python evaluate.py --questions questions.csv --k 5
```

`--questions` picks another CSV, `--k` changes how many chunks count as a hit.

**3. Read the output**

It prints the index size, a per-question table with PASS or FAIL and the rank of the correct file, the full retrieved file list for every miss, and the hit rate:

```text
Top-5 hit rate: 12/18 = 66.7%
```

A PASS at rank 1 means the correct file was the closest hit. A FAIL means the correct file was not among the retrieved chunks at all, which usually points at a file that needs to be split into more paragraphs, or a question worded differently from the notes.

## Limitations

These are the real limits of the current version.

- **Chunk boundaries cut through sentences.** Splitting on blank lines keeps whole paragraphs together, but a single paragraph longer than about 1000 characters is never split, and the embedding model only reads its first 256 tokens, so the rest of that paragraph is invisible to the search. There is no overlap between chunks either, so an idea that starts in one paragraph and continues in the next is split across two of them.
- **No reranking, no score threshold.** The five nearest chunks are always passed to the model, even when none of them is relevant. An off-topic question can therefore still produce a confident-sounding answer built from unrelated text. The source list shows which files were used, but it does not say how good the match was.
- **The number of retrieved chunks is fixed at 5.** `TOP_K` in `app.py` is the only place to change it. On a small dataset the search quietly uses fewer chunks, and `evaluate.py --k` lets me measure whether a different number would help.
- **The index is rebuilt on every start.** Chunk embeddings are recomputed each time the app launches, so startup gets slower as the dataset grows. Nothing is saved to disk.
- **Single turn, no conversation memory.** Each question is answered independently. Follow-up questions such as "what about the second one?" have nothing to refer to.
- **The evaluation number is mine to produce.** `evaluate.py` is a measuring tool, not a result. This README quotes no accuracy figure because I have not run it on a finished set of questions yet, and the 18 questions that ship with the repo are placeholders.
- **Retrieval quality depends on the embedder.** `all-MiniLM-L6-v2` is small and fast, and it matches wording more than meaning. A question phrased in words that do not appear in my notes can miss the right paragraph.
- **It depends on the Cohere API.** It needs a key, a network connection, and is subject to the account's rate limits. A local model would remove that dependency.
- **Minimal error handling.** If the API call fails, the user sees a raw error rather than a clear message.

## What I Would Improve Next

1. **Save the index to disk.** Use `faiss.write_index` and `faiss.read_index` so embeddings are computed once, not on every launch.
2. **Add a similarity threshold or a reranker.** Drop chunks that are clearly unrelated, so an off-topic question gets "I don't know" instead of an answer assembled from the wrong files.
3. **Overlap the chunks.** Give neighbouring chunks a shared sentence or two so an idea that crosses a paragraph break is not lost.
4. **Add conversation memory.** Keep the last few turns so follow-up questions work.
5. **Move generation to a local model.** Running an open model locally would remove the API key requirement and make the project free to run and easy for anyone to test.

## Project Files

- `app.py` – the pipeline: loading and chunking, embedding, FAISS index, retrieval with sources, prompt, Cohere call, Gradio interface.
- `evaluate.py` – scores the retrieval against `questions.csv` and prints the top-5 hit rate.
- `questions.csv` – 18 questions with an `expected_file` column to fill in.
- `requirements.txt` – pinned dependency versions.
- `.env.example` – template for the `COHERE_KEY` variable. Copy it to `.env`.
- `.gitignore` – keeps `venv/`, `.gradio/`, `__pycache__/`, `.env` and the key files out of git.
- `data/` – the `.txt` game files the app reads. The folder has to sit next to `app.py`, and the app only needs it at runtime. It is not in `.gitignore`, so it goes up with the repo unless you add it there.
