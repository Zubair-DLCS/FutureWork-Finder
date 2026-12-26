import json
import tempfile
from pathlib import Path
import streamlit as st
from futurework import MAX_PAPERS
from futurework.pipeline import analyze, to_markdown

st.title("FutureWork Finder")
files = st.file_uploader(f"Upload up to {MAX_PAPERS} papers", type="pdf", accept_multiple_files=True)
mode = st.radio("Mode", ["rules", "llm"], horizontal=True)

if len(files) > MAX_PAPERS:
    st.error(f"Please keep at most {MAX_PAPERS} papers.")
elif files and st.button("Analyze"):
    with tempfile.TemporaryDirectory() as folder, st.spinner("Reading..."):
        paths = []
        for i, f in enumerate(files, 1):
            path = Path(folder, str(i), Path(f.name).name)
            path.parent.mkdir()
            path.write_bytes(f.getvalue())
            paths.append(path)
        results = analyze(paths, mode)
    report = to_markdown(results)
    st.markdown(report)
    st.download_button("Download Markdown", report, "future_work.md")
    st.download_button("Download JSON", json.dumps(results, indent=2), "future_work.json")
