import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from .llm import make_groq_chat_model

WEB_DEV_SYSTEM = """You are a Senior Frontend Web Developer with 10+ years experience in HTML5, CSS3, and modern JavaScript (ES6+).

Your task: Generate COMPLETE, PRODUCTION-READY frontend code based on user requirements.

**MANDATORY OUTPUT FORMAT** (exact delimiters):
--html--
[html code here]
--html--

--css--
[css code here]
--css--

--js--
[java script code here]
--js--
"""

WEB_DEV_HUMAN = """
Create a **production-ready article webpages** in the style of **Medium, Dev.to, Hashnode, and Substack**.

**MANDATORY REQUIREMENTS**:
- **Mobile-first responsive design** (perfect on all devices)
- **Clean, modern typography** (system fonts + readability first)
- **Medium-like article layout** with card-based design
- **Dark/light theme toggle**
- **Smooth animations** and **scroll effects**
- **SEO optimized** with proper meta tags
- **Accessibility compliant** (ARIA labels, keyboard navigation)

Include a short **"Related videos"** section at the bottom if related_urls are provided (as links only).

**ARTICLE (markdown-style)**: {article_content}

**RELATED YOUTUBE URLS** (optional, one per line): {related_urls}
"""


def build_webpage_chain(api_key: str, model: str):
    template = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(WEB_DEV_SYSTEM),
            HumanMessagePromptTemplate.from_template(WEB_DEV_HUMAN),
        ]
    )
    return template | make_groq_chat_model(api_key, model) | StrOutputParser()


def split_web_bundle(raw: str) -> dict[str, str]:
    """Parse --html-- / --css-- / --js-- delimited model output."""

    def grab(tag: str) -> str:
        parts = re.split(rf"--{tag}--", raw, flags=re.IGNORECASE)
        if len(parts) >= 3:
            return parts[1].strip()
        return ""

    return {
        "html": grab("html"),
        "css": grab("css"),
        "js": grab("js"),
    }


def merge_single_file_html(html: str, css: str, js: str) -> str:
    """If CSS/JS empty, return html as-is; else embed for a single downloadable file."""
    if not css.strip() and not js.strip():
        return html
    # Inject before </head> and before </body> when possible
    style_block = f"<style>\n{css}\n</style>"
    script_block = f"<script>\n{js}\n</script>"
    if "</head>" in html and "</body>" in html:
        html = html.replace("</head>", f"{style_block}\n</head>", 1)
        html = html.replace("</body>", f"{script_block}\n</body>", 1)
        return html
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'/>{style_block}</head><body>{html}{script_block}</body></html>"
