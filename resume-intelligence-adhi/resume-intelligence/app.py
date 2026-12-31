import re
from collections import defaultdict

import fitz
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 180
CHUNK_OVERLAP = 40
MAX_EVIDENCE = 3
SKILL_VOCABULARY = [
    "python", "java", "javascript", "typescript", "c++", "rust", "sql",
    "pandas", "numpy", "scikit-learn", "machine learning", "deep learning",
    "tensorflow", "pytorch", "nlp", "statistics", "data analysis",
    "data visualization", "power bi", "tableau", "excel", "postgresql",
    "mysql", "mongodb", "fastapi", "rest api", "rest apis", "node.js",
    "react", "docker", "git", "aws", "azure", "gcp", "ci/cd", "llm",
    "rag", "vector search", "embeddings", "langchain", "airflow",
    "spark", "kubernetes", "feature engineering", "model evaluation",
]

st.set_page_config(page_title="Resume Intelligence", page_icon="📄", layout="wide")
st.title("Resume Intelligence")
st.caption("Local semantic resume search · Candidate ranking · Evidence-backed results")


@st.cache_resource(show_spinner="Loading local embedding model…")
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def extract_pdf_pages(pdf_bytes):
    pages = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_number, "text": text})
    return pages


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_words >= len(words):
            break
    return chunks


def find_skills(text):
    normalized = text.lower().replace("rest apis", "rest api")
    found = set()
    for skill in SKILL_VOCABULARY:
        pattern = r"(?<![\w+#.])" + re.escape(skill.lower()) + r"(?![\w+#.])"
        if re.search(pattern, normalized):
            found.add("rest api" if skill == "rest apis" else skill)
    return found


def build_index(uploaded_files, model):
    records = []
    vectors = []
    for file_number, uploaded_file in enumerate(uploaded_files):
        pages = extract_pdf_pages(uploaded_file.getvalue())
        full_text = "\n".join(page["text"] for page in pages)
        candidate_name = uploaded_file.name
        candidate_skills = sorted(find_skills(full_text))
        for page in pages:
            for chunk_number, chunk in enumerate(chunk_text(page["text"])):
                records.append({
                    "candidate_id": f"{file_number}:{candidate_name}",
                    "candidate_name": candidate_name,
                    "page": page["page"],
                    "chunk_number": chunk_number,
                    "text": chunk,
                    "skills": candidate_skills,
                })
                vectors.append(chunk)
    if not records:
        return [], np.empty((0, 384), dtype=np.float32)
    embeddings = model.encode(vectors, normalize_embeddings=True, convert_to_numpy=True)
    return records, embeddings


def retrieve_candidates(query, records, embeddings, model, min_similarity):
    query_embedding = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    similarities = embeddings @ query_embedding
    grouped = defaultdict(list)
    for record, score in zip(records, similarities):
        if float(score) >= min_similarity:
            item = dict(record)
            item["similarity"] = float(score)
            grouped[record["candidate_id"]].append(item)

    results = []
    required_skills = find_skills(query)
    for passages in grouped.values():
        passages.sort(key=lambda item: item["similarity"], reverse=True)
        strongest = passages[:MAX_EVIDENCE]
        scores = [item["similarity"] for item in strongest]
        detected = set(passages[0]["skills"])
        results.append({
            "candidate_name": passages[0]["candidate_name"],
            "score": float(np.mean(scores)),
            "matched_skills": sorted(required_skills & detected),
            "missing_skills": sorted(required_skills - detected),
            "evidence": strongest,
        })
    return sorted(results, key=lambda item: item["score"], reverse=True)


with st.sidebar:
    st.header("Search settings")
    min_similarity = st.slider(
        "Minimum passage similarity", min_value=0.10, max_value=0.80,
        value=0.30, step=0.05,
    )
    st.caption("Similarity is not a probability of candidate suitability.")

uploaded_files = st.file_uploader(
    "Upload resumes in PDF format", type=["pdf"], accept_multiple_files=True
)

if "records" not in st.session_state:
    st.session_state.records = []
    st.session_state.embeddings = np.empty((0, 384), dtype=np.float32)
    st.session_state.indexed_files = 0

if st.button("Index resumes", type="primary", disabled=not uploaded_files):
    try:
        model = load_embedding_model()
        with st.spinner("Extracting PDF text and creating local embeddings…"):
            records, embeddings = build_index(uploaded_files, model)
        st.session_state.records = records
        st.session_state.embeddings = embeddings
        st.session_state.indexed_files = len(uploaded_files)
        readable_candidates = len({record["candidate_id"] for record in records})
        if records:
            st.success(f"Indexed {len(records)} passages from {readable_candidates} readable resumes.")
        else:
            st.warning("No selectable text found. These PDFs may be scanned; OCR is not included.")
    except Exception as exc:
        st.error(f"Could not index the resumes: {exc}")

st.divider()
st.header("Search candidates")
query = st.text_area(
    "Enter a job description or search query",
    placeholder="Example: Seeking a Python developer with SQL, machine learning, and REST API experience.",
    height=120,
)

if st.button("Find matching candidates", disabled=not st.session_state.records or not query.strip()):
    try:
        model = load_embedding_model()
        results = retrieve_candidates(
            query.strip(), st.session_state.records,
            st.session_state.embeddings, model, min_similarity,
        )
        st.session_state.search_results = results
    except Exception as exc:
        st.error(f"Search failed: {exc}")

if "search_results" in st.session_state:
    results = st.session_state.search_results
    st.write(f"{len(results)} candidate(s) with matching evidence")
    if not results:
        st.info("No passages met the threshold. Try lowering the minimum passage similarity.")
    for rank, result in enumerate(results, start=1):
        with st.container(border=True):
            st.subheader(f"{rank}. {result['candidate_name']}")
            st.metric("Mean similarity of strongest passages", f"{result['score']:.3f}")
            left, right = st.columns(2)
            with left:
                st.markdown("**Detected matching skills**")
                st.write(", ".join(result["matched_skills"]) if result["matched_skills"] else "None detected")
            with right:
                st.markdown("**Required skills not detected**")
                st.write(", ".join(result["missing_skills"]) if result["missing_skills"] else "None")
            st.caption("Skill detection checks explicit text mentions; absence does not prove lack of ability.")
            with st.expander("Supporting evidence"):
                for evidence in result["evidence"]:
                    st.markdown(f"**Page {evidence['page']} · Similarity {evidence['similarity']:.3f}**")
                    st.write(evidence["text"])
