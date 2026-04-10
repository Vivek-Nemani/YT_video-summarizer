"""
YouTube → transcript → article (SummarizationMiddleware for long videos) → optional web page.

Run from this folder:

    set GROQ_API_KEY=gsk_...
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from youtube_article_app.pipeline import run_pipeline

st.set_page_config(page_title="YouTube → Article", layout="wide")


def main() -> None:
    st.title("YouTube → Article")
    st.caption("Paste a YouTube video URL to generate an article.")

    with st.sidebar:
        build_html = st.checkbox("Offer HTML download", value=True)

    url = st.text_input("Video URL", placeholder="https://www.youtube.com/watch?v=…")

    if not st.button("Generate", type="primary"):
        return

    url_clean = (url or "").strip()
    if not url_clean:
        st.warning("Enter a YouTube URL.")
        return

    try:
        with st.spinner("Transcript and article… (can take a minute)"):
            result = run_pipeline(
                youtube_url=url_clean,
                search_query=None,
                build_web_page=build_html,
            )
    except Exception as e:
        st.error(str(e))
        return

    article_tab, meta_tab = st.tabs(["Article", "Sources & download"])

    with article_tab:
        st.markdown(result.article_markdown)

    with meta_tab:
        st.markdown(f"[Open primary video]({result.primary_url})")
        if result.related_urls:
            st.markdown("**Related**")
            for u in result.related_urls:
                st.markdown(f"- [{u}]({u})")

        if build_html and result.html_single_file:
            st.download_button(
                "Download article.html",
                result.html_single_file,
                file_name="article.html",
                mime="text/html",
            )
            with st.expander("HTML preview (first 8000 characters)"):
                st.code(result.html_single_file[:8000], language="html")


if __name__ == "__main__":
    main()
