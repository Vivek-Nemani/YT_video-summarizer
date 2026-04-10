import ast
import re
from typing import List

from langchain_community.tools import YouTubeSearchTool


def parse_youtube_urls(raw: str) -> List[str]:
    """Parse YouTubeSearchTool output (stringified list or raw URLs)."""
    raw = (raw or "").strip()
    try:
        data = ast.literal_eval(raw)
        if isinstance(data, list):
            return [str(u).strip() for u in data if "youtube.com" in str(u) or "youtu.be" in str(u)]
    except (SyntaxError, ValueError, TypeError):
        pass
    return re.findall(r"https://www\.youtube\.com/watch\?v=[\w-]+(?:&[^\s'\"]+)?", raw)


def search_youtube_videos(query: str, max_results: int = 5) -> List[str]:
    """Return up to `max_results` watch URLs for a search query (unofficial search, no API key)."""
    tool = YouTubeSearchTool()
    raw = tool.run(query)
    urls = parse_youtube_urls(raw)
    # De-dupe preserving order
    seen = set()
    out = []
    for u in urls:
        base = u.split("&")[0]
        if base not in seen:
            seen.add(base)
            out.append(base)
        if len(out) >= max_results:
            break
    return out
