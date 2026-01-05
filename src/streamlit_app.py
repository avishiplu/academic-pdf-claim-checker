# src/streamlit_app.py

import sys
sys.path.append("src")

import streamlit as st

from pathlib import Path
import tempfile

import os

import re

FALLBACK_MSG = "This information is not available in the document."

def clean_text(t: str) -> str:
    if not t:
        return ""
    t = t.replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)        # collapse spaces
    t = re.sub(r"\n{3,}", "\n\n", t)     # collapse huge newlines
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)  # fix hyphen line breaks
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)  # join single line breaks
    return t.strip()



st.set_page_config(
    page_title="Academic PDF Claim-Checker RAG",
    layout="centered"
)

st.title("Academic PDF Claim-Checker (Strict, No Hallucinations)")
st.markdown(
    """
    **Academic, document-grounded decision-support tool**  
    Domain: Any academic PDFs (papers, reports, theses)
    """
)

st.subheader("1) Upload PDFs")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

# Create a temp folder to store uploads (per session)
if "upload_dir" not in st.session_state:
    st.session_state.upload_dir = Path(tempfile.mkdtemp(prefix="rag_uploads_"))

# Save uploaded PDFs to disk (PyPDFLoader needs file paths)
if uploaded_files:
    saved_paths = []
    for uf in uploaded_files:
        save_path = st.session_state.upload_dir / uf.name
        save_path.write_bytes(uf.getbuffer())
        saved_paths.append(str(save_path))

    # ✅ IMPORTANT: persist uploaded paths across reruns
    st.session_state.uploaded_pdf_paths = saved_paths

    st.success(f"Uploaded: {len(saved_paths)} PDF(s)")
    st.write("Saved files:")
    for p in saved_paths:
        st.write(f"- {Path(p).name}")
else:
    st.session_state.uploaded_pdf_paths = []
    st.info("No PDFs uploaded yet.")


st.subheader("2) Build Index (from uploaded PDFs)")

# Index status indicator
if "runtime_index_ready" not in st.session_state:
    st.session_state.runtime_index_ready = False

build_clicked = st.button("Build Index")

if build_clicked:
    pdf_paths = st.session_state.get("uploaded_pdf_paths", [])

    if not pdf_paths:
        st.error("No PDFs uploaded. Please upload PDFs first.")
    else:
        with st.spinner("Building index... (chunking + embeddings + FAISS)"):
            from langchain_community.document_loaders import PyPDFLoader
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            import faiss
            import numpy as np
            import os
            from dotenv import load_dotenv
            from openai import OpenAI

            load_dotenv()
            if not os.getenv("OPENAI_API_KEY"):
                st.stop()

            CHUNK_SIZE = 1000
            CHUNK_OVERLAP = 150
            EMBED_MODEL = "text-embedding-3-small"

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                separators=["\n\n", "\n", " ", ""],
            )

            # Load all pages with PyPDFLoader (simple + stable)
            docs = []
            for p in pdf_paths:
                loader = PyPDFLoader(p)
                page_docs = loader.load()
                for d in page_docs:
                    d.metadata["source_file"] = Path(p).name
                docs.extend(page_docs)

            # Light cleanup to make text more human-readable
            for d in docs:
                d.page_content = clean_text(d.page_content)



            chunks = splitter.split_documents(docs)

            texts = []
            metadatas = []
            for c in chunks:
                t = c.page_content.strip()
                if not t:
                    continue
                texts.append(t)
                metadatas.append({
                    "source_file": c.metadata.get("source_file"),
                    "page": c.metadata.get("page"),
                })

            client = OpenAI()
            resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
            vectors = np.array([item.embedding for item in resp.data], dtype="float32")

            dim = vectors.shape[1]
            index = faiss.IndexFlatL2(dim)
            index.add(vectors)

            st.session_state.runtime_index = index
            st.session_state.runtime_texts = texts
            st.session_state.runtime_metadatas = metadatas
            st.session_state.runtime_index_ready = True

        st.success(f"Index ready ✅ | chunks: {len(st.session_state.runtime_texts)}")
else:
    if st.session_state.get("runtime_index_ready"):
        st.success("Index status: READY ✅")
    else:
        st.info("Index status: NOT READY (upload PDFs + build index)")

# -----------------------------
# Runtime (uploaded PDFs) RAG helpers
# -----------------------------
def runtime_retrieve_top_k(query: str, k: int = 5):
    """
    Retrieve from the in-memory FAISS index built from uploaded PDFs.
    Returns the same shape as retriever.retrieve_top_k().
    """
    import numpy as np
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing.")

    if not st.session_state.get("runtime_index_ready", False):
        return []

    index = st.session_state.runtime_index
    texts = st.session_state.runtime_texts
    metadatas = st.session_state.runtime_metadatas

    client = OpenAI()
    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    qv = np.array(emb.data[0].embedding, dtype="float32").reshape(1, -1)

    distances, indices = index.search(qv, k)

    results = []
    for rank, idx in enumerate(indices[0], start=1):
        # FAISS may return -1 if something goes wrong
        if idx < 0:
            continue
        md = metadatas[idx]
        results.append({
            "rank": rank,
            "distance": float(distances[0][rank - 1]),
            "text": texts[idx],
            "source_file": md.get("source_file"),
            "page": md.get("page"),
        })
    return results


def runtime_grounded_answer(question: str, top_k: int = 5):
    """
    Grounded answer using ONLY uploaded PDFs (runtime index).
    Same style as rag.py but kept inside Streamlit file (UI phase).
    """
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing.")

    retrieved = runtime_retrieve_top_k(question, k=top_k)

    # Relevance gate (same idea as rag.py)
    RELEVANCE_DISTANCE_THRESHOLD = 0.75
    distances = [r.get("distance", 1.0) for r in retrieved]
    best_distance = min(distances) if distances else 1.0

    if best_distance > RELEVANCE_DISTANCE_THRESHOLD:
        return {
            "question": question,
            "answer": FALLBACK_MSG,
            "citations": [],
            "llm_called": False,
            "retrieved_chunks": 0,
            "retrieved": retrieved,
        }

    # Build context + citations
    context_parts = []
    citations = []
    for r in retrieved:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        sf = r.get("source_file")
        pg = r.get("page")
        context_parts.append(f"[SOURCE: {sf} | page: {pg}]\n{text}\n")
        citations.append({"source_file": sf, "page": pg})

    # Deduplicate citations
    seen = set()
    deduped = []
    for c in citations:
        key = (c.get("source_file"), c.get("page"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)

    system_prompt = (
        "You are a strictly grounded academic assistant.\n"
        "You MUST answer using ONLY the provided CONTEXT.\n"
        "If the CONTEXT does not contain the needed information, reply exactly:\n"
        "\"{FALLBACK_MSG}\".\n"
        "Do NOT use outside knowledge. Do NOT guess. Do NOT hallucinate.\n"
    )

    context_block = "\n---\n".join(context_parts)

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        "INSTRUCTIONS:\n"
        "Answer the QUESTION using ONLY the CONTEXT.\n"
    )

    client = OpenAI()
    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )

    answer_text = resp.choices[0].message.content.strip()

    return {
        "question": question,
        "answer": answer_text,
        "citations": deduped,
        "llm_called": True,
        "retrieved_chunks": len(retrieved),
        "retrieved": retrieved,
    }



question = st.text_area(
    "Enter your question:",
    placeholder="Example: Does the paper explicitly claim that X causes Y? If yes, quote the exact sentence(s) and cite page."
)

if st.button("Submit"):
    if not question.strip():
        st.warning("⚠️ Question is empty. Please enter a question.")
    else:
        # If user built a runtime index, we must use it for answering
        if not st.session_state.get("runtime_index_ready", False):
            st.error("Index is not ready. Please upload PDFs and click 'Build Index' first.")
            st.stop()

        result = runtime_grounded_answer(question, top_k=5)

        st.subheader("Result")

        llm_called = result.get("llm_called", False)
        retrieved_chunks = result.get("retrieved_chunks", 0)

        if llm_called:
            st.success(f"LLM called: YES | retrieved_chunks: {retrieved_chunks}")
        else:
            st.info(f"LLM called: NO | retrieved_chunks: {retrieved_chunks}")

        st.subheader("Answer")
        st.write(result.get("answer"))

        # UI-only retrieval for exact source inspection
        retrieved = result.get("retrieved", [])

        st.subheader("Retrieved passages (exact chunks)")

        for r in retrieved:
            title = (
                f"Passage #{r['rank']} | {r.get('source_file')} | "
                f"page {r.get('page')} | distance={r.get('distance'):.4f}"
            )
            with st.expander(title):
                st.text(r.get("text", "").strip())


        citations = result.get("citations", [])

        st.subheader("Sources")

        if not citations:
            st.write("No sources available.")
        else:
            seen = set()
            for c in citations:
                key = (c.get("source_file"), c.get("page"))
                if key in seen:
                    continue
                seen.add(key)
                st.write(f"- {c.get('source_file')} | page: {c.get('page')}")
