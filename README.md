# Pakistan Food Composition RAG

Chatbot over the *Food Composition Table for Pakistan (2001)*: Groq + FAISS + fastembed + Gradio.

The PDF is a scanned image with no text layer. It is read **once** with a Groq vision model into
`pages.json`; embeddings and the FAISS index are then built on every startup.

Get a free API key at https://console.groq.com/keys.

## Step 1: Run on Google Colab

Upload `app.py`, `requirements.txt` and the PDF (keep the name
`Book_Food_Composition_Table_for_Pakistan_.pdf`), then run:

```python
!pip install -r requirements.txt
import os, getpass
os.environ["GROQ_API_KEY"] = getpass.getpass("Groq API key: ")
!python app.py --extract      # one time, reads 52 pages
!python app.py                # open the gradio.live link
```

If Colab asks to restart after installing, restart and run the cells again (skip the install).
If extraction stops on a rate limit, run `--extract` again later: it resumes.
Then **download `pages.json`** and compare several rows with the book.

## Step 2: Upload to GitHub (web UI)

1. github.com → **New repository** (choose Private if you prefer).
2. **Add file → Upload files**: `app.py`, `requirements.txt`, `README.md`, `pages.json`, the PDF.
3. **Commit changes**. Never upload your API key.

## Step 3: Deploy on Render

1. render.com → **New → Web Service** → connect the repository.
2. Language: **Python 3**. Instance type: **Free**.
3. Build command: `pip install -r requirements.txt`
4. Start command: `python app.py`
5. Environment variables:
   - `GROQ_API_KEY` = your key
   - `PYTHON_VERSION` = `3.12.3`
6. **Create Web Service**.

## Notes

- Commit `pages.json`. Without it Render re-reads the PDF at each start, which is slow and uses quota.
- Free Render services sleep when idle, so the first visit afterwards is slow.
- Free tiers have limits (Render 512 MB RAM, Groq rate limits) that can change.
- The vision model is a Groq *preview* model. Override models with `GROQ_VISION_MODEL`
  and `GROQ_CHAT_MODEL`.
- To correct a misread value, edit `pages.json` and redeploy.
