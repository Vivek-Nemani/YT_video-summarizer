from langchain_community.document_loaders import YoutubeLoader


def extract_transcript(url: str) -> str:
    """Fetch plain transcript text from a YouTube watch URL."""
    loader = YoutubeLoader.from_youtube_url(url)
    docs = loader.load()
    if not docs:
        raise ValueError("No transcript returned for this URL (captions missing or restricted).")
    return docs[0].page_content
