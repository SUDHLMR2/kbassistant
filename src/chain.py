"""RAG chain: conversational memory -> question rewriting -> hybrid retrieval ->
reranking -> grounded answer with source citations."""

from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src import config
from src.models import get_llm
from src.retriever import HybridRetriever

logger = config.get_logger(__name__)

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = (
    "I couldn't find this information in the company documents. "
    "Please contact HR (hr@nimbustech.example) or the IT Service Desk for help."
)

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question as a standalone question that can be understood "
     "without the chat history. Resolve pronouns and references like 'it', 'that', "
     "'what about...' using the history. If it is already standalone, return it unchanged. "
     "Return ONLY the rewritten question."),
    ("human", "Chat history:\n{history}\n\nLatest question: {question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Employee Knowledge Assistant for Nimbus Technologies.\n"
     "Rules:\n"
     "1. Answer ONLY using the CONTEXT below. Do not use outside knowledge.\n"
     "2. If the context does not contain the answer, reply with exactly: " + NOT_FOUND_TOKEN + "\n"
     "3. If the context answers only part of the question, answer that part and clearly say "
     "what is not covered.\n"
     "4. Be concise and use bullet points for lists. Quote numbers exactly as written.\n"
     "5. Do not mention 'the context'; speak naturally.\n\n"
     "CONTEXT:\n{context}"),
    ("human", "{question}"),
])


@dataclass
class RAGResponse:
    answer: str
    sources: list[str] = field(default_factory=list)
    standalone_question: str = ""
    contexts: list[dict] = field(default_factory=list)  # for UI transparency
    found: bool = True


def format_history(history: list[dict], turns: int = config.MEMORY_TURNS) -> str:
    recent = history[-turns * 2:]
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent)


class KnowledgeAssistant:
    def __init__(self):
        self.retriever = HybridRetriever()
        self.llm = get_llm()
        self.condense_chain = CONDENSE_PROMPT | self.llm | StrOutputParser()
        self.answer_chain = ANSWER_PROMPT | self.llm | StrOutputParser()

    def condense_question(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        rewritten = self.condense_chain.invoke(
            {"history": format_history(history), "question": question}
        ).strip()
        logger.info("Rewritten question: %r -> %r", question, rewritten)
        return rewritten or question

    def answer(self, question: str, history: list[dict] | None = None) -> RAGResponse:
        history = history or []
        standalone = self.condense_question(question, history)

        results = self.retriever.retrieve(standalone)
        relevant = [(d, s) for d, s in results if s >= config.RERANK_MIN_SCORE]
        contexts = [
            {"source": d.metadata["source"], "score": round(s, 2), "text": d.page_content}
            for d, s in results
        ]

        # Hallucination guard #1: nothing relevant retrieved -> don't call the LLM at all
        if not relevant:
            return RAGResponse(NOT_FOUND_MESSAGE, [], standalone, contexts, found=False)

        context = "\n\n---\n\n".join(
            f"[Source: {d.metadata['source']}]\n{d.page_content}" for d, _ in relevant
        )
        reply = self.answer_chain.invoke({"context": context, "question": standalone}).strip()

        # Hallucination guard #2: LLM says context is insufficient
        if reply.startswith(NOT_FOUND_TOKEN):
            return RAGResponse(NOT_FOUND_MESSAGE, [], standalone, contexts, found=False)

        sources = list(dict.fromkeys(d.metadata["source"] for d, _ in relevant))  # unique, ordered
        return RAGResponse(reply, sources, standalone, contexts)
