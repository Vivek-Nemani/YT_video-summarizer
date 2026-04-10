from dataclasses import dataclass
from functools import lru_cache

from .config import get_groq_credentials
from .search import search_youtube_videos
from .summarizer import build_smart_summarizer
from .webpage import build_webpage_chain, merge_single_file_html, split_web_bundle


@lru_cache(maxsize=8)
def _cached_smart_summarizer(api_key: str, model: str):
    return build_smart_summarizer(api_key, model)


@lru_cache(maxsize=8)
def _cached_webpage_chain(api_key: str, model: str):
    return build_webpage_chain(api_key, model)


@dataclass
class PipelineResult:
    primary_url: str
    related_urls: list[str]
    article_markdown: str
    raw_web_output: str
    html_single_file: str
    html_part: str
    css_part: str
    js_part: str


def run_pipeline(
    *,
    youtube_url: str | None = None,
    search_query: str | None = None,
    max_related: int = 5,
    build_web_page: bool = True,
) -> PipelineResult:
    """
    Either pass `youtube_url` directly, or `search_query` to discover videos.
    When searching, the first URL is summarized; the rest are related links for the page.
    """
    related: list[str] = []
    primary = (youtube_url or "").strip()

    if search_query and not primary:
        found = search_youtube_videos(search_query, max_results=max(3, max_related + 1))
        if not found:
            raise ValueError("No videos found for that search. Try a different query.")
        primary = found[0]
        related = found[1 : max_related + 1]
    elif primary and search_query:
        # Enrich with related search results
        found = search_youtube_videos(search_query, max_results=max_related + 1)
        related = [u for u in found if u.split("?v=")[-1][:11] != primary.split("?v=")[-1][:11]][:max_related]

    if not primary:
        raise ValueError("Provide a YouTube URL or a search query.")

    groq_key, groq_model = get_groq_credentials()
    smart = _cached_smart_summarizer(groq_key, groq_model)
    article = smart.invoke(primary)

    if not build_web_page:
        return PipelineResult(
            primary_url=primary,
            related_urls=related,
            article_markdown=article,
            raw_web_output="",
            html_single_file="",
            html_part="",
            css_part="",
            js_part="",
        )

    web_chain = _cached_webpage_chain(groq_key, groq_model)
    related_block = "\n".join(related) if related else "(none)"
    raw_web = web_chain.invoke({"article_content": article, "related_urls": related_block})
    parts = split_web_bundle(raw_web)
    single = merge_single_file_html(parts["html"], parts["css"], parts["js"])

    return PipelineResult(
        primary_url=primary,
        related_urls=related,
        article_markdown=article,
        raw_web_output=raw_web,
        html_single_file=single,
        html_part=parts["html"],
        css_part=parts["css"],
        js_part=parts["js"],
    )
