"""RAG chatbot for the Food Composition Table for Pakistan (revised 2001).
The PDF is a scan, so pages are read once with a Groq vision model and cached in
pages.json. Embeddings and the FAISS index are built on every startup."""
import base64, io, json, os, re, sys, time

import faiss
import gradio as gr
import numpy as np
import pypdfium2 as pdfium
from fastembed import TextEmbedding
from groq import Groq

CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
PDF_PATH = os.getenv("PDF_PATH", "Book_Food_Composition_Table_for_Pakistan_.pdf")
CACHE = "pages.json"
client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=5)

# ---------- 1. Read the scanned PDF ----------
# (first Sr. No, last Sr. No) for each two-page spread, starting at PDF page 13
SPREADS = [(1,12),(13,23),(24,33),(34,43),(44,54),(55,64),(65,73),(74,82),(83,100),
           (101,116),(117,128),(129,140),(141,154),(155,163),(164,171),(172,184),(185,198)]
LEFT = ["English name","Urdu name","Scientific name","Energy kcal","Moisture g","Protein g",
        "Fat g","Carbohydrate g","Fibre g","Ash g"]
RIGHT = ["Calcium mg","Phosphorus mg","Iron mg","Zinc mg","Iodine ppm","Thiamin mg",
         "Riboflavin mg","Niacin mg","Vitamin C mg","Beta-carotene mcg","Vitamin A RE","Cholesterol mg"]
TEXT_PAGES = [2,3,4, *range(48,53), *range(54,59), *range(60,68)]  # PDF page numbers
GROUPS = [(23,"cereal"),(43,"legume"),(64,"vegetable"),(73,"root and tuber"),(82,"spice"),
          (116,"fruit"),(128,"nut and dry fruit"),(140,"dairy"),(154,"meat"),(163,"fish"),
          (171,"egg"),(184,"fat and oil"),(198,"sugar, sweet and beverage")]

def vision(pdf, page_no, prompt):
    image = pdf[page_no - 1].render(scale=2).to_pil().convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    reply = client.chat.completions.create(
        model=VISION_MODEL, temperature=0, max_completion_tokens=4096,
        reasoning_effort="none",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}}]}])
    return reply.choices[0].message.content

def read_table(pdf, page_no, columns, first, last):
    prompt = (f"Transcribe this food table. Output one line per row, Sr. No {first} to {last}, "
              f"fields separated by |, in this order: Sr|{'|'.join(columns)}. "
              "Copy values exactly as printed, even if odd. Use - for blank or dash. "
              'Replace ditto marks (") with the value above. No header, no other text.')
    for attempt in range(3):
        rows = {}
        for line in vision(pdf, page_no, prompt).splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            sr = cells[0].rstrip(".")
            if len(cells) == len(columns) + 1 and sr.isdigit() and first <= int(sr) <= last:
                rows[sr] = dict(zip(columns, cells[1:]))
        if len(rows) == last - first + 1:
            return rows
        print(f"Page {page_no}: got {len(rows)} rows, retrying")
    raise RuntimeError(f"Could not read page {page_no} completely. Run again to resume.")

def extract():
    data = {"foods": {}, "text": {}, "done": []}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            data = json.load(f)
    jobs = [13 + i for i in range(len(SPREADS) * 2)] + TEXT_PAGES
    todo = [p for p in jobs if p not in data["done"]]
    if not todo:
        return data
    pdf = pdfium.PdfDocument(PDF_PATH)
    for n, page in enumerate(todo, 1):
        print(f"Reading PDF page {page} ({n}/{len(todo)})", flush=True)
        if 13 <= page <= 46:
            first, last = SPREADS[(page - 13) // 2]
            columns = LEFT if page % 2 else RIGHT
            for sr, row in read_table(pdf, page, columns, first, last).items():
                data["foods"].setdefault(sr, {}).update(row)
        else:
            data["text"][str(page)] = vision(pdf, page,
                "Transcribe all text and tables on this page as plain text. Keep each "
                "recipe or dish heading with its values. No commentary.")
        data["done"].append(page)
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        time.sleep(2)  # be gentle with free-tier rate limits
    return data

# ---------- 2. Chunk, embed, index ----------
data = extract()
if "--extract" in sys.argv:
    sys.exit("Done. pages.json is ready.")

foods = []
for sr, row in sorted(data["foods"].items(), key=lambda kv: int(kv[0])):
    group = next(g for end, g in GROUPS if int(sr) <= end)
    body = "; ".join(f"{k}: {v}" for k, v in row.items())
    foods.append({"sr": int(sr), "group": group, "row": row,
                  "text": f"Food #{sr} ({group}), per 100 g edible portion. {body}"})

chunks = [f["text"] for f in foods]
for page, text in data["text"].items():
    for start in range(0, len(text), 900):
        chunks.append(f"[PDF page {page}] {text[start:start + 1100]}")

embedder = TextEmbedding("BAAI/bge-small-en-v1.5", threads=1)
vectors = np.array(list(embedder.embed(chunks, batch_size=16)), dtype="float32")
faiss.normalize_L2(vectors)
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
print(f"Indexed {len(chunks)} chunks ({len(foods)} foods)")

# ---------- 3. Retrieve ----------
NUTRIENTS = {"calorie": "Energy kcal", "energy": "Energy kcal", "protein": "Protein g",
             "fat": "Fat g", "carb": "Carbohydrate g", "fib": "Fibre g", "calcium": "Calcium mg",
             "phosphorus": "Phosphorus mg", "iron": "Iron mg", "zinc": "Zinc mg",
             "iodine": "Iodine ppm", "thiamin": "Thiamin mg", "riboflavin": "Riboflavin mg",
             "niacin": "Niacin mg", "vitamin c": "Vitamin C mg", "carotene": "Beta-carotene mcg",
             "vitamin a": "Vitamin A RE", "cholesterol": "Cholesterol mg", "moisture": "Moisture g"}

def number(value):
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None

def rankings(query):
    """Highest/lowest questions need the whole table, not just the nearest chunks."""
    q = query.lower()
    low = re.search(r"\b(lowest|least|low|minimum|fewest)\b", q)
    if not low and not re.search(r"\b(highest|most|high|rich|richest|top|best|maximum|sources?)\b", q):
        return []
    pool = [f for f in foods if any(re.search(rf"\b{w}(s|es)?\b", q)
            for w in f["group"].split(", ")[0].split(" and "))] or foods
    out = []
    for column in dict.fromkeys(c for k, c in NUTRIENTS.items() if re.search(rf"\b{k}", q)):
        scored = [(number(f["row"].get(column)), f) for f in pool]
        scored = sorted([s for s in scored if s[0] is not None], key=lambda s: s[0], reverse=not low)
        items = ", ".join(f"{f['row']['English name']} (#{f['sr']}) {v:g}" for v, f in scored[:10])
        out.append(f"RANKING by {column}, {'lowest' if low else 'highest'} first, "
                   f"{len(scored)} foods compared: {items}")
    return out

def retrieve(query, k=10):
    vec = np.array(list(embedder.query_embed(query)), dtype="float32")
    faiss.normalize_L2(vec)
    _, ids = index.search(vec, min(k, len(chunks)))
    words = set(re.findall(r"[a-z]{3,}", query.lower()))
    words |= {w[:-1] for w in words if w.endswith("s")}
    named = [f["text"] for f in foods if words & set(re.findall(r"[a-z]{3,}",
             f"{f['row'].get('English name', '')} {f['row'].get('Urdu name', '')}".lower()))]
    return list(dict.fromkeys(rankings(query) + named[:15] + [chunks[i] for i in ids[0] if i >= 0]))

# ---------- 4. Answer ----------
SYSTEM = """You answer questions using the Food Composition Table for Pakistan (revised 2001).
Use only the CONTEXT for figures and name the food and its Sr. No. Table values are per 100 g;
show the arithmetic when scaling to another amount. If the context lacks the answer, say so.
Never invent numbers. The values were machine-read from a scan and the book itself has some
implausible entries: point out any value that looks wrong. This is a 2001 reference, not medical
advice. For infant feeding, add that WHO now advises starting solid foods at 6 months.
Reply in the user's language."""

def as_text(content):
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))

def chat(message, history):
    past = [{"role": m["role"], "content": as_text(m["content"])} for m in history[-4:]]
    previous = next((m["content"] for m in reversed(past) if m["role"] == "user"), "")
    search = f"{previous} {message}" if len(message.split()) < 6 else message
    context = "\n".join(retrieve(search))
    try:
        reply = client.chat.completions.create(
            model=CHAT_MODEL, temperature=0.1, max_completion_tokens=2000,
            messages=[{"role": "system", "content": SYSTEM}, *past,
                      {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {message}"}])
        return reply.choices[0].message.content
    except Exception as error:
        return f"Groq request failed (rate limit or model change?): {error}"

demo = gr.ChatInterface(
    chat, title="🥘 Pakistan Food Composition Assistant",
    description="Ask about nutrients, comparisons, recipes and daily allowances.",
    examples=["How much protein is in 100 g of chana?", "Which fruits are highest in vitamin C?",
              "Compare chapati and paratha", "How is haleem made and what is in it?"],
    cache_examples=False)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)),
                share="google.colab" in sys.modules or bool(os.getenv("COLAB_RELEASE_TAG")))
