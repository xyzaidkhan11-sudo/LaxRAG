"""LangChain + Groq API client for grounded legal answer generation and streaming."""

from __future__ import annotations

import logging
from typing import Dict, Iterator, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_groq import ChatGroq

from app.config import settings
from app.llm.prompts import FOLLOWUP_REWRITE_PROMPT, LEGAL_CHAT_PROMPT
from app.retrieval.hybrid_retriever import RetrievedContext

logger = logging.getLogger(__name__)


def format_contexts_for_prompt(contexts: List[RetrievedContext]) -> str:
    """Format retrieved parent passages with full metadata headers for the LLM."""
    if not contexts:
        return "No relevant legal passages were retrieved."

    blocks: List[str] = []
    for idx, ctx in enumerate(contexts, start=1):
        meta = ctx.metadata
        act = meta.get("act_name") or meta.get("act_short") or "Unknown Act"
        doc = meta.get("document_name") or "Unknown Document"
        unit_type = meta.get("unit_type") or "Provision"
        unit_num = meta.get("unit_number") or ""
        chapter = meta.get("chapter") or ""
        part = meta.get("part") or ""
        page_start = meta.get("page_number", "?")
        page_end = meta.get("page_end", page_start)
        page_str = f"{page_start}" if page_start == page_end else f"{page_start}-{page_end}"

        header_parts = [f"Source [{idx}]", f"Act: {act}", f"Document: {doc}"]
        if part:
            header_parts.append(f"Part: {part}")
        if chapter:
            header_parts.append(f"Chapter: {chapter}")
        if unit_num:
            header_parts.append(f"{unit_type}: {unit_num}")
        header_parts.append(f"Page: {page_str}")

        blocks.append(f"--- {' | '.join(header_parts)} ---\n{ctx.text}")

    return "\n\n".join(blocks)


def _to_langchain_history(history: List[Dict[str, str]], max_turns: int = 6) -> List[BaseMessage]:
    """Convert chat history dicts into LangChain BaseMessage objects."""
    messages: List[BaseMessage] = []
    for msg in history[-(max_turns * 2) :]:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


class GroqLegalLLM:
    """Wrapper around LangChain ChatGroq with graceful error handling and streaming."""

    def __init__(self) -> None:
        self.api_key = settings.groq_api_key.strip()
        self.model_name = settings.groq_model

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key != "your_groq_api_key_here")

    def _get_llm(self, streaming: bool = False) -> ChatGroq:
        if not self.is_configured:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Please set a valid Groq API key in your .env file."
            )
        return ChatGroq(
            api_key=self.api_key,
            model=self.model_name,
            temperature=settings.groq_temperature,
            max_tokens=settings.groq_max_tokens,
            streaming=streaming,
        )

    def contextualize_query(self, question: str, history: List[Dict[str, str]]) -> str:
        """Rewrite a follow-up question into a standalone search query using history."""
        if not history or not self.is_configured:
            return question
        try:
            lc_history = _to_langchain_history(history, max_turns=4)
            if not lc_history:
                return question
            chain = FOLLOWUP_REWRITE_PROMPT | self._get_llm(streaming=False)
            resp = chain.invoke({"history": lc_history, "question": question})
            rewritten = (resp.content or "").strip()
            return rewritten if rewritten else question
        except Exception as exc:
            logger.warning("Query contextualization failed, using original query: %s", exc)
            return question

    def generate_answer(
        self,
        question: str,
        contexts: List[RetrievedContext],
        history: List[Dict[str, str]] | None = None,
    ) -> str:
        """Generate a grounded legal answer synchronously."""
        if not contexts:
            return (
                "The indexed legal documents do not contain relevant passages for your query. "
                "Please rephrase your question or specify an Act, Section, or Article "
                "(e.g., BNS 2023 Section 103, BSA 2023 Section 63, or Constitution Article 21)."
            )

        lc_history = _to_langchain_history(history or [])
        formatted_ctx = format_contexts_for_prompt(contexts)
        chain = LEGAL_CHAT_PROMPT | self._get_llm(streaming=False)
        response = chain.invoke(
            {
                "context": formatted_ctx,
                "history": lc_history,
                "question": question,
            }
        )
        return str(response.content or "").strip()

    def stream_answer(
        self,
        question: str,
        contexts: List[RetrievedContext],
        history: List[Dict[str, str]] | None = None,
    ) -> Iterator[str]:
        """Stream grounded legal answer tokens from Groq."""
        if not contexts:
            yield (
                "The indexed legal documents do not contain relevant passages for your query. "
                "Please rephrase your question or specify an Act, Section, or Article "
                "(e.g., BNS 2023 Section 103, BSA 2023 Section 63, or Constitution Article 21)."
            )
            return

        lc_history = _to_langchain_history(history or [])
        formatted_ctx = format_contexts_for_prompt(contexts)
        chain = LEGAL_CHAT_PROMPT | self._get_llm(streaming=True)
        for chunk in chain.stream(
            {
                "context": formatted_ctx,
                "history": lc_history,
                "question": question,
            }
        ):
            token = getattr(chunk, "content", "")
            if token:
                yield str(token)
