
import os

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.environ.get("LOGIDOC_API_URL", "http://localhost:8000")

st.set_page_config(page_title="LogiDoc AI", page_icon="📦", layout="wide")

if "document_id" not in st.session_state:
    st.session_state.document_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []


def upload_file(file) -> dict | None:
    files = {"file": (file.name, file.getvalue())}
    resp = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=60)
    if resp.status_code != 200:
        st.error(f"Upload failed: {resp.json().get('detail', resp.text)}")
        return None
    return resp.json()


def fetch_entities(doc_id: str) -> dict | None:
    resp = requests.post(f"{API_BASE_URL}/entities/{doc_id}", timeout=1800)
    if resp.status_code != 200:
        st.error(f"Entity extraction failed: {resp.json().get('detail', resp.text)}")
        return None
    return resp.json()


def fetch_summary(doc_id: str) -> dict | None:
    resp = requests.post(f"{API_BASE_URL}/summarize/{doc_id}", timeout=1800)
    if resp.status_code != 200:
        st.error(f"Summarization failed: {resp.json().get('detail', resp.text)}")
        return None
    return resp.json()


def ask_question(doc_id: str, question: str) -> dict | None:
    resp = requests.post(
        f"{API_BASE_URL}/ask",
        json={"document_id": doc_id, "question": question},
        timeout=600,
    )
    if resp.status_code != 200:
        st.error(f"Question answering failed: {resp.json().get('detail', resp.text)}")
        return None
    return resp.json()



with st.sidebar:
    st.title("📦 LogiDoc AI")
    st.caption("AI document intelligence for logistics paperwork")

    st.subheader("Upload a document")
    uploaded_file = st.file_uploader("Shipping invoice / customs declaration", type=["pdf", "txt"])

    if uploaded_file is not None:
        if st.button("Process Document", type="primary", use_container_width=True):
            with st.spinner("Parsing document..."):
                result = upload_file(uploaded_file)
            if result:
                st.session_state.document_id = result["document_id"]
                st.session_state.filename = result["filename"]
                st.session_state.qa_history = []
                st.success(f"Loaded {result['filename']} ({result['char_count']} chars)")

    st.divider()
    backend_status = "🟢 Connected" if st.session_state.get("_backend_ok", True) else "🔴 Unreachable"
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=3)
        st.caption(f"Backend: 🟢 {API_BASE_URL}" if r.status_code == 200 else f"Backend: 🔴 {API_BASE_URL}")
    except requests.exceptions.RequestException:
        st.caption(f"Backend: 🔴 unreachable at {API_BASE_URL}")


st.title("Logistics Document Analyzer")

if not st.session_state.document_id:
    st.info("Upload a shipping invoice or customs declaration from the sidebar to get started.")
    st.stop()

st.caption(f"Active document: **{st.session_state.filename}** (`{st.session_state.document_id}`)")

tab_entities, tab_summary, tab_qa, tab_raw = st.tabs(
    ["🏷️ Entities", "📝 Summary", "💬 Ask a Question", "📄 Raw Text"]
)

with tab_entities:
    col_btn, col_export = st.columns([1, 1])
    with col_btn:
        if st.button("Extract Entities"):
            with st.spinner("Running BERT NER + logistics field extraction..."):
                data = fetch_entities(st.session_state.document_id)
            if data:
                st.session_state.entities = data

    if "entities" in st.session_state:
        with col_export:
            csv_url = f"{API_BASE_URL}/entities/{st.session_state.document_id}/export"
            try:
                csv_resp = requests.get(csv_url, timeout=30)
                if csv_resp.status_code == 200:
                    st.download_button(
                        "Download as CSV",
                        data=csv_resp.content,
                        file_name=f"entities_{st.session_state.document_id}.csv",
                        mime="text/csv",
                    )
            except requests.exceptions.RequestException:
                pass

        data = st.session_state.entities
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Logistics Fields")
            fields = data["logistics_fields"]
            if fields:
                rows = [{"Field": k.replace("_", " ").title(), "Value": ", ".join(v)} for k, v in fields.items()]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.write("No logistics-specific fields detected.")

        with col2:
            st.subheader("Named Entities")
            ents = data["generic_entities"]
            if ents:
                df = pd.DataFrame(ents).rename(
                    columns={"text": "Entity", "label": "Type", "score": "Confidence"}
                )
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.write("No generic named entities detected.")

with tab_summary:
    if st.button("Generate Summary"):
        with st.spinner("Summarizing with BART..."):
            data = fetch_summary(st.session_state.document_id)
        if data:
            st.session_state.summary = data["summary"]

    if "summary" in st.session_state:
        st.write(st.session_state.summary)

with tab_qa:
    question = st.text_input("Ask a question about this document", placeholder="What is the invoice number?")
    if st.button("Get Answer") and question:
        with st.spinner("Finding answer..."):
            data = ask_question(st.session_state.document_id, question)
        if data:
            st.session_state.qa_history.insert(0, data)

    for qa in st.session_state.qa_history:
        with st.container(border=True):
            st.markdown(f"**Q:** {qa['question']}")
            st.markdown(f"**A:** {qa['answer']}")
            st.caption(f"Confidence: {qa['confidence']:.2%}")

with tab_raw:
    doc_resp = requests.get(f"{API_BASE_URL}/documents/{st.session_state.document_id}", timeout=10)
    if doc_resp.status_code == 200:
        st.text_area("Extracted text", doc_resp.json()["text"], height=400)
