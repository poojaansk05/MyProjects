# AI Study Buddy

A lightweight Streamlit app that acts as an AI study assistant. Upload your notes (PDF/TXT) and:
- Ask questions that the agent answers using your notes.
- Get concise summaries.
- Generate short quizzes.

## Quick start

1. Create a Python 3.9+ virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate      # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:
   ```bash
   streamlit run app.py
   ```

4. Provide your OpenAI API key in the sidebar (or set the environment variable `OPENAI_API_KEY`).

## Notes and tips

- This project uses OpenAI's Embedding and ChatCompletion APIs. Using `gpt-3.5-turbo` is recommended to reduce cost.
- For large documents, increase the chunk size in the sidebar to reduce the number of embeddings.
- The semantic search here uses simple cosine similarity on OpenAI embeddings — no external vector DB required.

## Included files
- `app.py` — Streamlit application
- `utils.py` — helpers for PDF, embeddings, and similarity
- `requirements.txt`
- `README.md`
- `sample_notes.txt` — a tiny sample text you can open locally

## License
MIT
