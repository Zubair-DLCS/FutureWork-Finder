"""Browser interface for FutureWork Finder."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from futurework import MAX_PAPERS
from futurework.review import review
from futurework.pipeline import analyze, to_markdown

st.set_page_config(page_title="FutureWork Finder", page_icon="🔎")
workspace = st.sidebar.selectbox("Workspace", ["Find future work", "Review sentences", "Compare reviews"])
if workspace == "Compare reviews":
    from futurework.coordinator import show
    show(st)
    st.stop()
if workspace == "Review sentences":
    from futurework.annotate import show
    show(st)
    st.stop()

st.title("FutureWork Finder")
st.write("Find research directions proposed by the authors. Check each passage against its PDF page.")
files = st.file_uploader(f"Choose up to {MAX_PAPERS} searchable PDFs", type="pdf",
                         accept_multiple_files=True)
mode = st.radio("Extraction method", ["hybrid", "hybrid-llm", "scibert", "context", "rules", "llm", "semantic", "rerank", "domain-nlp", "domain-bio", "full-expanded", "full-control", "two-stage"], horizontal=True,
                format_func={"two-stage":"SciBERT + Qwen (experimental)", "full-expanded":"Full SciBERT · Expanded", "full-control":"Full SciBERT · Control", "domain-nlp": "SciBERT · NLP", "domain-bio": "SciBERT · Biomedical",
                             "rerank": "Semantic + SciBERT", "semantic": "Semantic + Ollama", "hybrid": "Hybrid offline", "hybrid-llm": "Hybrid + Ollama",
                             "scibert": "SciBERT", "context": "Context BERT",
                             "rules": "Legacy rules", "llm": "Legacy model"}.get)
ready = True
if mode == "two-stage":
    st.caption("Local expanded SciBERT retrieves candidates. Qwen checks them in context. "
               "Each result includes the page of a matching PDF block. See README.md for both model downloads.")
    st.warning("Experimental. CPU verification can be slow. Check rejected passages before excluding a paper.")
if mode.startswith(("domain-","full-")):
    st.caption("Complete the optional SciBERT setup in README.md. Local SciBERT scores every extracted sentence. Full modes also need the corresponding verified model ZIP.")
    st.warning("Experimental screening aid. Review the original paper and passages below the cutoff before excluding any study.")
if mode == "context":
    st.caption("Uses a related sentence from the same section when available. Requires the optional context model from README.md.")
if mode == "scibert":
    st.caption("Local sentence classifier. Requires the optional SciBERT setup in README.md. Check each quote against the PDF.")
if mode.startswith("hybrid"):
    st.caption("Selects original passages using intent cues and a trained classifier. "
               "Hybrid + Ollama also reviews uncertain candidates with nearby text.")
if mode == "semantic":
    st.warning("Experimental. Most selections were false positives in the pilot. Check the original page and read unselected text before drawing conclusions.")
    st.text("Embedding model: " + os.getenv("FWF_EMBED_MODEL", "all-minilm"))
if mode == "rerank":
    st.warning("Experimental. SciBERT ranks retrieved sentences locally. Check the PDF for false positives and missed proposals.")
if mode in ("llm", "hybrid-llm", "semantic", "rerank"):
    host = urlsplit(os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")).hostname
    st.warning("Paper text will be sent to the configured model server.")
    if mode == "rerank":
        st.text(f"Embedding server: {host}  •  Model: {os.getenv('FWF_EMBED_MODEL', 'all-minilm')}")
    else:
        st.text(f"Server: {host}  •  Model: {os.getenv('LLM_MODEL', 'llama3.1:8b')}")
    ready = st.checkbox("I agree to send these papers to this server.")
else:
    st.caption("Runs on the machine hosting this app. No external model or API key required.")

selection = (mode, [(f.name, hashlib.sha256(f.getbuffer()).hexdigest()) for f in files])
if st.session_state.get("selection") != selection:
    st.session_state.pop("results", None)
    st.session_state.pop("review", None)
    st.session_state.selection = selection

if len(files) > MAX_PAPERS:
    st.error(f"Please keep at most {MAX_PAPERS} papers.")
elif len({digest for _, digest in selection[1]}) < len(files):
    st.error("Remove duplicate PDF files before comparing papers.")
elif st.button("Analyze papers", type="primary", disabled=not files or not ready):
    with tempfile.TemporaryDirectory() as folder, st.spinner("Reading papers…"):
        paths = []
        for i, f in enumerate(files, 1):
            path = Path(folder, str(i), Path(f.name).name)
            path.parent.mkdir()
            path.write_bytes(f.getbuffer())
            paths.append(path)
        st.session_state.results = analyze(paths, mode)
        st.session_state.pop("review", None)
        st.session_state.batch = st.session_state.get("batch", 0) + 1

if "results" in st.session_state:
    results = st.session_state.results
    review(results)
    st.divider()
    count = sum(len(r["items"]) for r in results)
    st.header(f"Results · {count} candidate{'s' if count != 1 else ''}")
    st.caption("Labels describe selection methods. Check the passage and its meaning before citing.")
    left, right = st.columns(2)
    left.download_button("Download Markdown", to_markdown(results), "future_work.md", "text/markdown")
    right.download_button("Download JSON", json.dumps(results, indent=2, ensure_ascii=False),
                          "future_work.json", "application/json")
    for i, result in enumerate(results, 1):
        st.divider()
        st.text(f"{i}. {result['paper']}")
        if "topic" in result:
            topic = result["topic"]
            st.caption("Estimated field · " + topic["field"] + (" · " + ", ".join(topic["terms"]) if topic["terms"] else ""))
        if result["error"]:
            st.error("Could not analyze this PDF.")
            st.text(result["error"])
        elif not result["items"]:
            st.info("No matching passages found. Check the discussion and conclusion manually.")
        for item in result["items"]:
            with st.container(border=True):
                st.text(f"PDF p. {item['page']}  ·  {item['section']}  ·  {item['confidence']}")
                if "verifier_margin" in item:
                    st.caption(f"Source index {item['source_index']} · SciBERT {item['scibert']:.3f} · "
                               f"Qwen margin {item['verifier_margin']:.2f} · Combined score {item['score']:.2f}")
                if "domain" in item:
                    st.caption(f"Ranking score {item['score']:.3f} · Selection cutoff {item['cutoff']:.2f}")
                st.text(item["direction"])
                if item["direction"] != item["quote"]:
                    st.caption("Model-supplied quotation")
                    st.text(item["quote"])

        queue = result.get("review_queue", [])
        if queue:
            with st.expander(f"Other passages to check ({len(queue)})"):
                st.caption("These passages did not pass automatic selection. They are ordered by "
                           "classifier score and appear only in the paper JSON, outside the findings.")
                for passage in queue:
                    st.text(f"PDF p. {passage['page']} · {passage['section']}")
                    if "reason" in passage and mode == "two-stage":
                        st.caption(passage["reason"])
                    st.text(passage["text"])
