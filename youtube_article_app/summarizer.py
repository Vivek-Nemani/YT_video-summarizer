from __future__ import annotations

from typing import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    LONG_TRANSCRIPT_WORD_THRESHOLD,
    SUMMARY_MW_KEEP_TOKENS,
    SUMMARY_MW_TRIGGER_TOKENS,
)
from .llm import make_groq_chat_model
from .transcript import extract_transcript

ARTICLE_SYSTEM = (
    "You are a Professional Article Writer specializing in writing articles for Medium, LinkedIn, and tech blogs."
)

ARTICLE_HUMAN = """
Transform YouTube transcript into **engaging, professional articles** with:

**CRITICAL INSTRUCTIONS**:
- **IGNORE** Introductionary notes like welcome, In this video
- **IGNORE** all channel names, "subscribe", "like", "comment", "follow", "check description"
- **IGNORE** marketing phrases: "my course", "my discord", "affiliate links", "sponsors"
- **FOCUS ONLY** on technical content, code, tutorials, actionable insights

**MANDATORY ARTICLE STRUCTURE** (exact Medium/LinkedIn format):
- Write in **first-person professional tone**
- Use **bold subheadings**, **numbered lists**.
- Include **code snippets** for technical videos
- Make **Actionable Steps** copy-paste ready
- End with **short summary of the article**
{transcript}
"""

def _summarizer_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(ARTICLE_SYSTEM),
            HumanMessagePromptTemplate.from_template(ARTICLE_HUMAN),
        ]
    )


def get_text_chunks(text: str, chunk_size: int = 5000, chunk_overlap: int = 200) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_text(text)


def build_recursive_summarize_fn(llm: BaseChatModel) -> Callable[[str], str]:
    agent = create_agent(
        model=llm,
        tools=[],
        system_prompt=ARTICLE_SYSTEM,
        middleware=[
            SummarizationMiddleware(
                model=llm,
                trigger=("tokens", SUMMARY_MW_TRIGGER_TOKENS),
                keep=("tokens", SUMMARY_MW_KEEP_TOKENS),
            ),
        ],
    )

    chunk_user_instructions = """
You are summarizing technical content.

Current summary:
{running_summary}

New content:
{chunk}

While summarizing the text in the form of article strictly follow
**CRITICAL INSTRUCTIONS**:
- **IGNORE** Introductionary notes like welcome, In this video
- **IGNORE** all channel names, "subscribe", "like", "comment", "follow", "check description"
- **IGNORE** marketing phrases: "my course", "my discord", "affiliate links", "sponsors"
- **FOCUS ONLY** on technical content, code, tutorials, actionable insights

**MANDATORY ARTICLE STRUCTURE** (exact Medium/LinkedIn format):
- Write in **first-person professional tone**
- Use **bold subheadings**, **numbered lists**.
- Include **code snippets** for technical videos
- Make **Actionable Steps** copy-paste ready
- End with **short summary of the article**
"""

    def recursive_summarize(text: str) -> str:
        chunks = get_text_chunks(text)
        running_summary = ""
        for chunk in chunks:
            user_content = chunk_user_instructions.format(running_summary=running_summary, chunk=chunk)
            response = agent.invoke({"messages": [{"role": "user", "content": user_content}]})
            running_summary = response["messages"][-1].content
        return running_summary

    return recursive_summarize


def estimate_long_transcript(link: str) -> bool:
    """True → use middleware/chunk path (≥ threshold words)."""
    transcript = extract_transcript(link)
    return len(transcript.split()) >= LONG_TRANSCRIPT_WORD_THRESHOLD


def build_smart_summarizer(api_key: str, model: str):
    """
    Input: YouTube URL string.
    Output: Markdown-style article string (no webpage HTML).
    """
    llm = make_groq_chat_model(api_key, model)
    summarizer_prompt = _summarizer_prompt()
    recursive_summarize = build_recursive_summarize_fn(llm)

    base_summarizer = (
        RunnablePassthrough()
        | RunnableLambda(extract_transcript)
        | summarizer_prompt
        | llm
        | StrOutputParser()
    )

    long_summarizer = (
        RunnablePassthrough() | RunnableLambda(extract_transcript) | RunnableLambda(recursive_summarize)
    )

    return RunnableBranch(
        (RunnableLambda(estimate_long_transcript), long_summarizer),
        base_summarizer,
    )
