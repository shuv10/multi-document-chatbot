"""
Multi-Document RAG Chatbot — single-file Streamlit app
=======================================================

Stack:
  - Frontend:   Streamlit
  - Auth:       SQLite + salted SHA-256 password hashing
  - Database:   SQLite (users, documents, chunks, chat_history, logs)
  - PDF Parse:  LlamaParse
  - Chunking:   Recursive character splitter (size=900, overlap=150)
  - Embeddings: Gemini (models/text-embedding-004)
  - Vector DB:  FAISS (cosine similarity via normalized vectors)
  - LLM:        Groq (llama-3.3-70b-versatile)
  - Env vars:   loaded from .env via python-dotenv (never typed into the UI)

Run:
    pip install streamlit faiss-cpu llama-parse groq google-generativeai \
                python-dotenv tavily-python pypdf numpy --break-system-packages
    streamlit run multi.py

.env should contain:
    GROQ_API_KEY=...
    GEMINI_API_KEY=...
    LLAMA_CLOUD_API_KEY=...
    TAVILY_API_KEY=...
"""

import os
import io
import json
import time
import hmac
import hashlib
import logging
import sqlite3
import secrets
import contextlib
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv

# ------------------------------------------------------------------
# Environment / API keys (NEVER accept these from the UI)
# ------------------------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_EMBED_MODEL = "models/text-embedding-004"
EMBED_DIM = 768  # text-embedding-004 output size

# ------------------------------------------------------------------
# Paths / constants
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
PARSED_DIR = BASE_DIR / "parsed_docs"
INDEX_DIR = BASE_DIR / "vector_store"
DB_PATH = BASE_DIR / "database.db"
LOG_PATH = BASE_DIR / "app.log"
FAISS_INDEX_PATH = INDEX_DIR / "index.faiss"
FAISS_MAP_PATH = INDEX_DIR / "index_map.json"

for d in (UPLOAD_DIR, PARSED_DIR, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 5
DEFAULT_SIM_THRESHOLD = 0.0
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 1024

ALLOWED_EXTENSIONS = {".pdf", ".md", ".json"}

# ------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------
logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("rag_app")


def log_event(event_type: str, message: str, user: str = None):
    entry = f"[{event_type}] user={user or '-'} | {message}"
    logger.info(entry)
    try:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO logs (event_type, message, username, created_at) VALUES (?,?,?,?)",
                (event_type, message, user, datetime.utcnow().isoformat()),
            )
            conn.commit()
    except Exception:
        pass  # logging must never crash the app


# ------------------------------------------------------------------
# Database
# ------------------------------------------------------------------
@contextlib.contextmanager
def get_conn():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                is_admin INTEGER DEFAULT 0,
                created_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                filetype TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                parse_status TEXT DEFAULT 'pending',
                embed_status TEXT DEFAULT 'pending',
                uploaded_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                chunk_uid TEXT UNIQUE NOT NULL,
                filename TEXT,
                page_number INTEGER,
                source_type TEXT,
                text TEXT,
                char_len INTEGER,
                embedded INTEGER DEFAULT 0,
                created_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT,
                message TEXT,
                username TEXT,
                created_at TEXT
            )
        """)
        conn.commit()


# ------------------------------------------------------------------
# Auth
# ------------------------------------------------------------------
def hash_password(password: str, salt: str = None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return digest.hex(), salt


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    digest, _ = hash_password(password, salt)
    return hmac.compare_digest(digest, expected_hash)


def register_user(username: str, password: str) -> tuple[bool, str]:
    if not username or not password:
        return False, "Username and password are required."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    pw_hash, salt = hash_password(password)
    try:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, salt, created_at) VALUES (?,?,?,?)",
                (username, pw_hash, salt, datetime.utcnow().isoformat()),
            )
            conn.commit()
        log_event("AUTH", f"New user registered: {username}")
        return True, "Registration successful. Please log in."
    except sqlite3.IntegrityError:
        return False, "Username already exists."


def login_user(username: str, password: str) -> tuple[bool, str]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username=?", (username,)
        ).fetchone()
    if not row:
        return False, "Invalid username or password."
    if verify_password(password, row["salt"], row["password_hash"]):
        log_event("AUTH", "Login success", user=username)
        return True, "Login successful."
    log_event("AUTH", "Login failed (bad password)", user=username)
    return False, "Invalid username or password."


# ------------------------------------------------------------------
# File utilities
# ------------------------------------------------------------------
def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_duplicate(username: str, file_hash: str) -> bool:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM documents WHERE username=? AND file_hash=?",
            (username, file_hash),
        ).fetchone()
    return row is not None


def save_uploaded_file(username: str, uploaded_file) -> dict:
    data = uploaded_file.getvalue()
    file_hash = file_sha256(data)
    ext = Path(uploaded_file.name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")
    if len(data) == 0:
        raise ValueError("Uploaded file is empty.")
    if is_duplicate(username, file_hash):
        raise ValueError(f"Duplicate file already uploaded: {uploaded_file.name}")

    user_dir = UPLOAD_DIR / username
    user_dir.mkdir(parents=True, exist_ok=True)
    save_path = user_dir / uploaded_file.name
    save_path.write_bytes(data)

    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO documents
               (username, filename, filepath, filetype, file_hash, uploaded_at)
               VALUES (?,?,?,?,?,?)""",
            (username, uploaded_file.name, str(save_path), ext, file_hash,
             datetime.utcnow().isoformat()),
        )
        conn.commit()
        doc_id = cur.lastrowid

    log_event("UPLOAD", f"Uploaded {uploaded_file.name} ({ext})", user=username)
    return {"id": doc_id, "filename": uploaded_file.name, "filepath": str(save_path), "filetype": ext}


# ------------------------------------------------------------------
# Parsing
# ------------------------------------------------------------------
def parse_pdf_with_llamaparse(filepath: str) -> str:
    """Parse a PDF into clean markdown text using LlamaParse."""
    if not LLAMA_CLOUD_API_KEY:
        raise RuntimeError("LLAMA_CLOUD_API_KEY not set in .env")
    try:
        from llama_parse import LlamaParse
    except ImportError as e:
        raise RuntimeError("llama-parse package not installed") from e

    parser = LlamaParse(api_key=LLAMA_CLOUD_API_KEY, result_type="markdown", verbose=False)
    documents = parser.load_data(filepath)
    return "\n\n".join(d.text for d in documents)


def parse_markdown(filepath: str) -> str:
    return Path(filepath).read_text(encoding="utf-8", errors="ignore")


def parse_json_to_text(filepath: str) -> str:
    raw = Path(filepath).read_text(encoding="utf-8", errors="ignore")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON file: {e}")

    def flatten(obj, prefix=""):
        lines = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                lines.extend(flatten(v, f"{prefix}{k}: " if not prefix else f"{prefix}.{k}: "))
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                lines.extend(flatten(item, f"{prefix}[{i}] "))
        else:
            lines.append(f"{prefix}{obj}")
        return lines

    return "\n".join(flatten(data))


def process_document(doc_row) -> str:
    """Route a document to the right parser and return clean text."""
    filepath = doc_row["filepath"]
    ext = doc_row["filetype"]
    try:
        if ext == ".pdf":
            text = parse_pdf_with_llamaparse(filepath)
        elif ext == ".md":
            text = parse_markdown(filepath)
        elif ext == ".json":
            text = parse_json_to_text(filepath)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        parsed_path = PARSED_DIR / f"{doc_row['id']}_{Path(doc_row['filename']).stem}.md"
        parsed_path.write_text(text, encoding="utf-8")

        with get_conn() as conn:
            conn.execute("UPDATE documents SET parse_status=? WHERE id=?", ("done", doc_row["id"]))
            conn.commit()
        log_event("PARSE", f"Parsed {doc_row['filename']}", user=doc_row["username"])
        return text
    except Exception as e:
        with get_conn() as conn:
            conn.execute("UPDATE documents SET parse_status=? WHERE id=?", ("failed", doc_row["id"]))
            conn.commit()
        log_event("ERROR", f"Parse failed for {doc_row['filename']}: {e}", user=doc_row["username"])
        raise


# ------------------------------------------------------------------
# Chunking (recursive character splitter, no external deps required)
# ------------------------------------------------------------------
def recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(txt, seps):
        if len(txt) <= chunk_size:
            return [txt] if txt.strip() else []
        if not seps:
            return [txt[i:i + chunk_size] for i in range(0, len(txt), chunk_size)]
        sep = seps[0]
        parts = txt.split(sep) if sep else list(txt)
        chunks, current = [], ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > chunk_size:
                    chunks.extend(_split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        return chunks

    raw_chunks = [c.strip() for c in _split(text, separators) if c.strip()]

    # apply overlap
    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks
    overlapped = []
    for i, c in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(c)
        else:
            prev_tail = raw_chunks[i - 1][-chunk_overlap:]
            overlapped.append((prev_tail + " " + c).strip())
    return overlapped


def chunk_document(doc_row, text: str, chunk_size: int, chunk_overlap: int) -> int:
    pieces = recursive_split(text, chunk_size, chunk_overlap)
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        for idx, piece in enumerate(pieces):
            chunk_uid = f"doc{doc_row['id']}_chunk{idx}_{secrets.token_hex(4)}"
            conn.execute(
                """INSERT INTO chunks
                   (document_id, username, chunk_uid, filename, page_number,
                    source_type, text, char_len, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (doc_row["id"], doc_row["username"], chunk_uid, doc_row["filename"],
                 None, doc_row["filetype"], piece, len(piece), now),
            )
        conn.commit()
    log_event("CHUNK", f"Created {len(pieces)} chunks for {doc_row['filename']}", user=doc_row["username"])
    return len(pieces)


# ------------------------------------------------------------------
# Embeddings (Gemini)
# ------------------------------------------------------------------
def get_gemini_client():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set in .env")
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    return genai


def embed_texts(texts: list[str], task_type="retrieval_document") -> list[list[float]]:
    genai = get_gemini_client()
    vectors = []
    for t in texts:
        try:
            resp = genai.embed_content(model=GEMINI_EMBED_MODEL, content=t, task_type=task_type)
            vectors.append(resp["embedding"])
        except Exception as e:
            log_event("ERROR", f"Embedding failed: {e}")
            vectors.append([0.0] * EMBED_DIM)
    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text], task_type="retrieval_query")[0]


# ------------------------------------------------------------------
# Vector store (FAISS, cosine via L2-normalized vectors)
# ------------------------------------------------------------------
def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    return vecs / norms


def load_faiss_index():
    import faiss
    if FAISS_INDEX_PATH.exists() and FAISS_MAP_PATH.exists():
        index = faiss.read_index(str(FAISS_INDEX_PATH))
        id_map = json.loads(FAISS_MAP_PATH.read_text())
        return index, id_map
    index = faiss.IndexFlatIP(EMBED_DIM)  # inner product on normalized vecs = cosine
    return index, []


def save_faiss_index(index, id_map):
    import faiss
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    FAISS_MAP_PATH.write_text(json.dumps(id_map))


def rebuild_faiss_index(username: str):
    """Rebuild the FAISS index from all embedded chunks belonging to a user."""
    import faiss
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT chunk_uid, text FROM chunks WHERE username=? AND embedded=1",
            (username,),
        ).fetchall()
    if not rows:
        index = faiss.IndexFlatIP(EMBED_DIM)
        save_faiss_index(index, [])
        return 0

    texts = [r["text"] for r in rows]
    vectors = np.array(embed_texts(texts), dtype="float32")
    vectors = _normalize(vectors)
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(vectors)
    id_map = [r["chunk_uid"] for r in rows]
    save_faiss_index(index, id_map)
    log_event("EMBED", f"Rebuilt FAISS index with {len(rows)} vectors", user=username)
    return len(rows)


def add_new_embeddings(username: str, chunk_rows):
    """Embed only chunks that are not embedded yet, then append to the index."""
    import faiss
    pending = [r for r in chunk_rows if not r["embedded"]]
    if not pending:
        return 0

    texts = [r["text"] for r in pending]
    vectors = np.array(embed_texts(texts), dtype="float32")
    vectors = _normalize(vectors)

    index, id_map = load_faiss_index()
    index.add(vectors)
    id_map.extend([r["chunk_uid"] for r in pending])
    save_faiss_index(index, id_map)

    with get_conn() as conn:
        for r in pending:
            conn.execute("UPDATE chunks SET embedded=1 WHERE chunk_uid=?", (r["chunk_uid"],))
        conn.execute(
            "UPDATE documents SET embed_status='done' WHERE id=?",
            (pending[0]["document_id"],),
        )
        conn.commit()

    log_event("EMBED", f"Embedded {len(pending)} new chunks", user=username)
    return len(pending)


def retrieve_top_k(username: str, query: str, top_k: int, sim_threshold: float,
                    filter_filename: str = None):
    index, id_map = load_faiss_index()
    if index.ntotal == 0:
        return []

    q_vec = np.array([embed_query(query)], dtype="float32")
    q_vec = _normalize(q_vec)

    search_k = min(max(top_k * 5, top_k), index.ntotal)
    scores, indices = index.search(q_vec, search_k)

    results = []
    with get_conn() as conn:
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(id_map):
                continue
            if score < sim_threshold:
                continue
            chunk_uid = id_map[idx]
            row = conn.execute(
                "SELECT * FROM chunks WHERE chunk_uid=? AND username=?",
                (chunk_uid, username),
            ).fetchone()
            if not row:
                continue
            if filter_filename and filter_filename != "All" and row["filename"] != filter_filename:
                continue
            results.append({
                "chunk_uid": chunk_uid,
                "score": float(score),
                "filename": row["filename"],
                "page_number": row["page_number"],
                "text": row["text"],
            })
            if len(results) >= top_k:
                break
    return results


# ------------------------------------------------------------------
# LLM (Groq)
# ------------------------------------------------------------------
def get_groq_client():
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not set in .env")
    from groq import Groq
    return Groq(api_key=GROQ_API_KEY)


RAG_SYSTEM_PROMPT = """You are a helpful assistant answering questions using ONLY the
provided context chunks retrieved from the user's documents. If the answer is not
contained in the context, say you don't have enough information — do not make things up.
Always cite which source filename / chunk ID supports each claim you make, inline like [source: filename, chunk: chunk_uid]."""


def generate_answer(query: str, retrieved_chunks: list[dict], chat_history: list[dict],
                     temperature: float, max_tokens: int) -> str:
    client = get_groq_client()

    context_blocks = []
    for c in retrieved_chunks:
        context_blocks.append(
            f"[chunk: {c['chunk_uid']} | source: {c['filename']} | score: {c['score']:.3f}]\n{c['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no relevant context found)"

    messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
    for turn in chat_history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({
        "role": "user",
        "content": f"Context:\n{context_text}\n\nQuestion: {query}",
    })

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return completion.choices[0].message.content
    except Exception as e:
        log_event("ERROR", f"LLM generation failed: {e}")
        return f"⚠️ Sorry, I couldn't generate an answer due to an API error: {e}"


# ------------------------------------------------------------------
# Streamlit app
# ------------------------------------------------------------------
st.set_page_config(page_title="Multi-Document RAG Chatbot", page_icon="📚", layout="wide")
init_db()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "theme" not in st.session_state:
    st.session_state.theme = "Light"
if "settings" not in st.session_state:
    st.session_state.settings = {
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "sim_threshold": DEFAULT_SIM_THRESHOLD,
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": DEFAULT_MAX_TOKENS,
    }


def apply_theme():
    if st.session_state.theme == "Dark":
        st.markdown("""
            <style>
            .stApp { background-color: #0e1117; color: #e6e6e6; }
            </style>
        """, unsafe_allow_html=True)


apply_theme()


# ---------------------- Auth screen ----------------------
def render_auth_screen():
    st.title("📚 Multi-Document RAG Chatbot")
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Login")
        if submitted:
            ok, msg = login_user(username.strip(), password)
            if ok:
                st.session_state.authenticated = True
                st.session_state.username = username.strip()
                st.rerun()
            else:
                st.error(msg)

    with tab_register:
        with st.form("register_form"):
            new_username = st.text_input("Choose a username", key="reg_username")
            new_password = st.text_input("Choose a password", type="password", key="reg_password")
            confirm_password = st.text_input("Confirm password", type="password", key="reg_confirm")
            submitted = st.form_submit_button("Register")
        if submitted:
            if new_password != confirm_password:
                st.error("Passwords do not match.")
            else:
                ok, msg = register_user(new_username.strip(), new_password)
                (st.success if ok else st.error)(msg)


# ---------------------- Upload Documents page ----------------------
def render_upload_page():
    st.header("📤 Upload Documents")
    st.caption("Supported formats: PDF, Markdown (.md), JSON (.json)")

    uploaded_files = st.file_uploader(
        "Drag and drop files here, or browse",
        type=["pdf", "md", "json"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Upload & Process"):
        progress = st.progress(0.0, text="Starting...")
        total = len(uploaded_files)
        for i, f in enumerate(uploaded_files):
            try:
                progress.progress((i) / total, text=f"Saving {f.name}...")
                doc = save_uploaded_file(st.session_state.username, f)

                progress.progress((i + 0.3) / total, text=f"Parsing {f.name}...")
                with get_conn() as conn:
                    doc_row = conn.execute("SELECT * FROM documents WHERE id=?", (doc["id"],)).fetchone()
                text = process_document(doc_row)

                progress.progress((i + 0.6) / total, text=f"Chunking {f.name}...")
                n_chunks = chunk_document(
                    doc_row, text,
                    st.session_state.settings["chunk_size"],
                    st.session_state.settings["chunk_overlap"],
                )

                progress.progress((i + 0.85) / total, text=f"Embedding {f.name}...")
                with get_conn() as conn:
                    chunk_rows = conn.execute(
                        "SELECT * FROM chunks WHERE document_id=?", (doc["id"],)
                    ).fetchall()
                add_new_embeddings(st.session_state.username, chunk_rows)

                st.success(f"✅ {f.name}: parsed, {n_chunks} chunks created and embedded.")
            except Exception as e:
                st.error(f"❌ {f.name}: {e}")
                log_event("ERROR", f"Upload pipeline failed for {f.name}: {e}", user=st.session_state.username)
            progress.progress((i + 1) / total)
        st.rerun()


# ---------------------- Document Management page ----------------------
def render_document_management_page():
    st.header("🗂️ Document Management")
    with get_conn() as conn:
        docs = conn.execute(
            "SELECT * FROM documents WHERE username=? ORDER BY uploaded_at DESC",
            (st.session_state.username,),
        ).fetchall()

    if not docs:
        st.info("No documents uploaded yet.")
        return

    for doc in docs:
        with st.expander(f"📄 {doc['filename']}  —  parse: {doc['parse_status']} | embed: {doc['embed_status']}"):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.write(f"**Type:** {doc['filetype']}")
                st.write(f"**Uploaded:** {doc['uploaded_at']}")
            with col2:
                if st.button("🔁 Reprocess", key=f"reprocess_{doc['id']}"):
                    try:
                        with get_conn() as conn:
                            conn.execute("DELETE FROM chunks WHERE document_id=?", (doc["id"],))
                            conn.commit()
                        text = process_document(doc)
                        n = chunk_document(doc, text, st.session_state.settings["chunk_size"],
                                            st.session_state.settings["chunk_overlap"])
                        with get_conn() as conn:
                            rows = conn.execute("SELECT * FROM chunks WHERE document_id=?", (doc["id"],)).fetchall()
                        add_new_embeddings(st.session_state.username, rows)
                        st.success(f"Reprocessed: {n} chunks.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Reprocess failed: {e}")
            with col3:
                if st.button("♻️ Rebuild Embeddings", key=f"rebuild_{doc['id']}"):
                    try:
                        with get_conn() as conn:
                            conn.execute("UPDATE chunks SET embedded=0 WHERE document_id=?", (doc["id"],))
                            conn.commit()
                        n = rebuild_faiss_index(st.session_state.username)
                        st.success(f"Rebuilt index with {n} vectors.")
                    except Exception as e:
                        st.error(f"Rebuild failed: {e}")
            with col4:
                if st.button("🗑️ Delete", key=f"delete_{doc['id']}"):
                    try:
                        with get_conn() as conn:
                            conn.execute("DELETE FROM chunks WHERE document_id=?", (doc["id"],))
                            conn.execute("DELETE FROM documents WHERE id=?", (doc["id"],))
                            conn.commit()
                        Path(doc["filepath"]).unlink(missing_ok=True)
                        rebuild_faiss_index(st.session_state.username)
                        st.success("Deleted.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Delete failed: {e}")

    st.divider()
    if st.button("🔄 Refresh Vector Index (rebuild from all docs)"):
        n = rebuild_faiss_index(st.session_state.username)
        st.success(f"Vector index refreshed with {n} vectors.")


# ---------------------- Chunk Viewer page ----------------------
def render_chunk_viewer_page():
    st.header("🔍 Chunk Viewer")
    with get_conn() as conn:
        docs = conn.execute(
            "SELECT DISTINCT filename FROM chunks WHERE username=?",
            (st.session_state.username,),
        ).fetchall()
    filenames = ["All"] + [d["filename"] for d in docs]

    col1, col2 = st.columns([2, 1])
    with col1:
        search_term = st.text_input("Search chunk text")
    with col2:
        filter_doc = st.selectbox("Filter by document", filenames)

    query = "SELECT * FROM chunks WHERE username=?"
    params = [st.session_state.username]
    if filter_doc != "All":
        query += " AND filename=?"
        params.append(filter_doc)
    if search_term:
        query += " AND text LIKE ?"
        params.append(f"%{search_term}%")
    query += " ORDER BY id DESC LIMIT 200"

    with get_conn() as conn:
        chunks = conn.execute(query, params).fetchall()

    st.caption(f"{len(chunks)} chunk(s) shown (max 200)")
    for c in chunks:
        with st.expander(f"🧩 {c['chunk_uid']} — {c['filename']} ({c['char_len']} chars)"):
            st.text_area("Chunk text", c["text"], height=120, key=f"chunk_text_{c['id']}")
            st.json({
                "chunk_id": c["chunk_uid"],
                "document_id": c["document_id"],
                "source_type": c["source_type"],
                "page_number": c["page_number"],
                "embedded": bool(c["embedded"]),
            })


# ---------------------- Chat page ----------------------
def render_chat_page():
    st.header("💬 Chat with your Documents")

    with get_conn() as conn:
        docs = conn.execute(
            "SELECT DISTINCT filename FROM documents WHERE username=?",
            (st.session_state.username,),
        ).fetchall()
    filenames = ["All"] + [d["filename"] for d in docs]
    filter_doc = st.selectbox("Restrict to document (optional)", filenames)

    col_a, col_b = st.columns([5, 1])
    with col_b:
        if st.button("🧹 Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    user_query = st.chat_input("Ask a question about your uploaded documents...")
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks..."):
                try:
                    retrieved = retrieve_top_k(
                        st.session_state.username, user_query,
                        st.session_state.settings["top_k"],
                        st.session_state.settings["sim_threshold"],
                        filter_doc,
                    )
                except Exception as e:
                    st.error(f"Retrieval failed: {e}")
                    retrieved = []

            if retrieved:
                with st.expander(f"📎 Retrieved {len(retrieved)} chunk(s) used for this answer"):
                    for rank, r in enumerate(retrieved, 1):
                        st.markdown(
                            f"**#{rank}** | score: `{r['score']:.3f}` | source: `{r['filename']}` | chunk: `{r['chunk_uid']}`"
                        )
                        st.caption(r["text"][:400] + ("..." if len(r["text"]) > 400 else ""))
            else:
                st.info("No relevant chunks found above the similarity threshold.")

            with st.spinner("Generating answer..."):
                try:
                    answer = generate_answer(
                        user_query, retrieved, st.session_state.chat_history,
                        st.session_state.settings["temperature"],
                        st.session_state.settings["max_tokens"],
                    )
                except Exception as e:
                    answer = f"⚠️ Error generating answer: {e}"
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        with get_conn() as conn:
            now = datetime.utcnow().isoformat()
            conn.execute("INSERT INTO chat_history (username, role, content, created_at) VALUES (?,?,?,?)",
                         (st.session_state.username, "user", user_query, now))
            conn.execute("INSERT INTO chat_history (username, role, content, created_at) VALUES (?,?,?,?)",
                         (st.session_state.username, "assistant", answer, now))
            conn.commit()
        log_event("CHAT", f"Q: {user_query[:80]}", user=st.session_state.username)

        st.download_button(
            "⬇️ Export last answer (Markdown)",
            data=f"**Q:** {user_query}\n\n**A:** {answer}",
            file_name="chat_export.md",
            mime="text/markdown",
        )


# ---------------------- Settings page ----------------------
def render_settings_page():
    st.header("⚙️ Settings")
    s = st.session_state.settings

    st.subheader("Retrieval & Chunking")
    s["chunk_size"] = st.slider("Chunk size (characters)", 200, 3000, s["chunk_size"], step=50)
    s["chunk_overlap"] = st.slider("Chunk overlap (characters)", 0, 500, s["chunk_overlap"], step=10)
    s["top_k"] = st.slider("Top-K retrieval", 1, 20, s["top_k"])
    s["sim_threshold"] = st.slider("Similarity threshold (cosine)", 0.0, 1.0, float(s["sim_threshold"]), step=0.05)

    st.subheader("LLM Generation")
    s["temperature"] = st.slider("Temperature", 0.0, 1.0, float(s["temperature"]), step=0.05)
    s["max_tokens"] = st.slider("Max output tokens", 128, 4096, s["max_tokens"], step=128)

    st.subheader("Appearance")
    st.session_state.theme = st.radio("Theme", ["Light", "Dark"],
                                       index=0 if st.session_state.theme == "Light" else 1)

    st.info("Note: chunk size/overlap changes apply to newly uploaded or reprocessed documents only.")
    st.caption("API keys are loaded exclusively from your .env file and are never entered here.")


# ---------------------- Admin dashboard ----------------------
def render_admin_page():
    st.header("📊 Admin Dashboard")
    with get_conn() as conn:
        total_users = conn.execute("SELECT COUNT(*) c FROM users").fetchone()["c"]
        total_docs = conn.execute(
            "SELECT COUNT(*) c FROM documents WHERE username=?", (st.session_state.username,)
        ).fetchone()["c"]
        total_chunks = conn.execute(
            "SELECT COUNT(*) c FROM chunks WHERE username=?", (st.session_state.username,)
        ).fetchone()["c"]
        total_embedded = conn.execute(
            "SELECT COUNT(*) c FROM chunks WHERE username=? AND embedded=1", (st.session_state.username,)
        ).fetchone()["c"]
        total_queries = conn.execute(
            "SELECT COUNT(*) c FROM chat_history WHERE username=? AND role='user'", (st.session_state.username,)
        ).fetchone()["c"]

    storage_bytes = sum(
        f.stat().st_size for f in (UPLOAD_DIR / st.session_state.username).glob("**/*")
        if (UPLOAD_DIR / st.session_state.username).exists() and f.is_file()
    ) if (UPLOAD_DIR / st.session_state.username).exists() else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Users (system-wide)", total_users)
    c2.metric("Your Documents", total_docs)
    c3.metric("Your Chunks", total_chunks)
    c4, c5, c6 = st.columns(3)
    c4.metric("Embedded Chunks", total_embedded)
    c5.metric("Your Queries", total_queries)
    c6.metric("Storage Used", f"{storage_bytes / 1024:.1f} KB")

    st.subheader("Recent Logs")
    with get_conn() as conn:
        logs = conn.execute(
            "SELECT * FROM logs WHERE username=? ORDER BY id DESC LIMIT 50",
            (st.session_state.username,),
        ).fetchall()
    for lg in logs:
        st.caption(f"`{lg['created_at']}` [{lg['event_type']}] {lg['message']}")


# ---------------------- Main app shell ----------------------
def render_app():
    with st.sidebar:
        st.title("📚 RAG Chatbot")
        st.caption(f"Logged in as **{st.session_state.username}**")
        page = st.radio(
            "Navigate",
            ["Chat", "Upload Documents", "Document Management", "Chunk Viewer", "Settings", "Admin Dashboard"],
        )
        st.divider()
        if st.button("🚪 Logout"):
            log_event("AUTH", "Logout", user=st.session_state.username)
            st.session_state.authenticated = False
            st.session_state.username = None
            st.session_state.chat_history = []
            st.rerun()

    if page == "Chat":
        render_chat_page()
    elif page == "Upload Documents":
        render_upload_page()
    elif page == "Document Management":
        render_document_management_page()
    elif page == "Chunk Viewer":
        render_chunk_viewer_page()
    elif page == "Settings":
        render_settings_page()
    elif page == "Admin Dashboard":
        render_admin_page()


# ---------------------- Entry point ----------------------
if not st.session_state.authenticated:
    render_auth_screen()
else:
    render_app()