"""Interactive review with session-local evidence and decisions."""
from datetime import date
import json
import re

import requests
import streamlit as st

from .gaps import compare, informative, markdown, search, terms


def review(results):
    state = st.session_state
    if "review" not in state:
        state.review = {"groups": compare(results), "years": {}, "excluded": []}
    report = state.review
    groups = report["groups"]
    st.header("Research gap review")
    if not groups:
        st.info("No source-matched directions to compare.")
        return
    repeated = sum(g["recurring"] for g in groups)
    st.write(f"**{repeated} recurring** · {len(groups) - repeated} single-paper directions")
    st.caption("Groups use shared words in source quotations. Check scope and attribution. "
               "Unverified model quotes are excluded. Counts refer to distinct uploaded files.")
    prefix = f"batch{state.batch}_"
    with st.expander("Source years and DOI exclusions", expanded=True):
        st.caption("Use publication years from the papers. Blank years allow offline comparison only. "
                   "Changing a year or exclusion clears searches and decisions. Export before editing.")
        years = {}
        for n, result in enumerate(results, 1):
            years[n] = st.number_input(f"P{n} · {result['paper']}", min_value=1000,
                                       max_value=date.today().year, value=None, step=1,
                                       placeholder="Publication year", key=prefix + str(n))
        raw = st.text_area("Optional DOIs to exclude, one per line", key=prefix + "exclude")
        excluded = sorted({re.sub(r"^https?://(dx\.)?doi.org/", "", x.strip().lower())
                           for x in raw.splitlines() if x.strip()})
        if years != report["years"] or excluded != report["excluded"]:
            report.update(years=years, excluded=excluded)
            for g in groups:
                for k in ("search", "decision", "notes"):
                    g.pop(k, None)
            report["revision"] = report.get("revision", 0) + 1

    st.subheader("Compare directions")
    rows = [{"ID": i, "Shared terms": ", ".join(g["shared"]) or "No topic terms",
             "Papers": ", ".join(f"P{n}" for n in g["papers"]),
             "Screening": g.get("search", {}).get("assessment", "Not searched"),
             "Review": g.get("decision", "Pending")} for i, g in enumerate(groups, 1)]
    table = st.empty()
    index = st.selectbox("Inspect a direction", range(len(groups)),
                         format_func=lambda i: f"{i+1}. {groups[i]['query'] or 'No topic terms'}",
                         key=prefix + "focus")
    group = groups[index]
    for source in group["sources"]:
        st.text(f"P{source['paper']} · {source['section']} · p. {source['page']}")
        st.text(source["quote"])
    st.subheader("Check later publications")
    key = f"{prefix}g{index}_"
    query = st.text_input("Terms to send to Crossref", group["query"], max_chars=220,
                          key=key + "terms")
    group["edited_query"] = query
    cutoff = max((years[n] or 0 for n in group["papers"]))
    missing = any(not years[n] for n in group["papers"])
    enabled = not missing and cutoff < date.today().year and informative(set(terms(query)))
    if missing:
        st.info("Enter the year for each paper in this group to enable search.")
    elif cutoff >= date.today().year:
        st.info("No later calendar year is available yet.")
    elif not enabled:
        st.info("Enter at least two distinct terms, including a specific topic.")
    else:
        st.caption(f"Search from {cutoff + 1} through today. Only the query and search parameters "
                   "are sent to Crossref. Up to 20 records are screened.")
    if not informative(set(terms(" ".join(group["shared"])))):
        st.caption("Too few specific terms in this passage. Edited searches can return topic leads only.")
    if "search" in group:
        st.caption("Repeating this search replaces this direction’s results and review notes.")
    if st.button("Search Crossref", disabled=not enabled, key=key + "submit"):
        try:
            with st.spinner("Checking later titles and abstracts…"):
                result = search(group, years, query, excluded)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            st.error("Crossref search failed. Retry later. Any previous results below are unchanged.")
        else:
            group["search"] = result
            group["run"] = group.get("run", 0) + 1
            group.pop("decision", None)
            group.pop("notes", None)

    if "search" in group:
        result = group["search"]
        st.write("**" + result["assessment"] + "**")
        st.text(f"Last query · {result['query']} · {result['searched']}")
        if result["query"] != query:
            st.warning("The search terms have changed. Results below refer to the previous query.")
        st.caption(f"{result['retrieved']} records retrieved · {len(result['hits'])} retained. "
                   "Check full texts before deciding. A limited search cannot establish novelty.")
        for hit in result["hits"]:
            with st.expander(f"{hit['status']} · {hit['year']} · {hit['title']}"):
                st.text(hit["type"] + " · Shared terms: " + ", ".join(hit["matched"]))
                st.text(hit["evidence"] or "No qualifying result sentence available.")
                st.link_button("Open publication", hit["url"])
        revision = f"{key}{report['revision']}_{group['run']}_"
        options = ["Pending", "Addressed", "Partially addressed", "Still uncertain", "Unrelated"]
        group["decision"] = st.selectbox("Your assessment after reading the papers", options,
                                         index=options.index(group.get("decision", "Pending")),
                                         key=revision + "decision")
        group["notes"] = st.text_area("Evidence, DOI and remaining questions", group.get("notes", ""),
                                      key=revision + "notes")
        rows[index]["Screening"] = result["assessment"]
        rows[index]["Review"] = group["decision"]
    table.dataframe(rows, hide_index=True)
    a, b = st.columns(2)
    a.download_button("Gap review · Markdown", markdown(report), "gap_review.md", "text/markdown")
    b.download_button("Gap review · JSON", json.dumps(report, indent=2, ensure_ascii=False),
                      "gap_review.json", "application/json")
