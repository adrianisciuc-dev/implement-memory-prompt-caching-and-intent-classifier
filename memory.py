"""
Temă 1 — Conversation Memory: LangGraph + PostgreSQL persistence

Pattern: PersistentMemory din sectiunea4 injectat manual în nodul LangGraph.
Istoricul supraviețuiește restarturilor — trăiește în PostgreSQL, nu în RAM.
"""
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from sectiunea4_slide3_schema import Base
from sectiunea4_slide3_schema import Session as ConvSession
from sectiunea4_slide4_memory_manager import PersistentMemory, unit_of_work

load_dotenv(override=True)

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://skillab:skillab_dev@localhost:5432/skillab"
)
engine = create_engine(DATABASE_URL)
Base.metadata.create_all(engine)  # idempotent — creează tabelele dacă nu există
session_factory = sessionmaker(engine, expire_on_commit=False)

memory = PersistentMemory(session_factory, window=10)
llm = ChatAnthropic(
    model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
    temperature=0,
)


# ── State extins față de MessagesState — include session_id pentru routing DB
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str


def _ensure_session(session_id: str) -> None:
    """FK constraint: sessions.id trebuie să existe înainte de INSERT chat_messages."""
    with unit_of_work(session_factory) as db:
        if db.get(ConvSession, session_id) is None:
            db.add(ConvSession(id=session_id, user_id="tema-user"))


def agent_node(state: AgentState) -> dict:
    session_id = state["session_id"]
    _ensure_session(session_id)

    # 1. LOAD — istoricul din PostgreSQL (ultimele 10 mesaje)
    history_dicts = memory.load_messages(session_id)
    history: list[BaseMessage] = [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in history_dicts
    ]

    # 2. INVOKE — istoria persistată + mesajul curent
    all_messages = history + list(state["messages"])
    response = llm.invoke(all_messages)

    # 3. SAVE — persistăm noul turn în PostgreSQL
    user_content = state["messages"][-1].content
    memory.save_message(session_id, "user", user_content)
    memory.save_message(session_id, "assistant", response.content)

    return {"messages": [response]}


builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()


def chat(session_id: str, user_input: str) -> str:
    result = graph.invoke({
        "messages": [HumanMessage(content=user_input)],
        "session_id": session_id,
    })
    return result["messages"][-1].content


if __name__ == "__main__":
    sid = "tema-memory-demo"

    print("--- Turn 1 ---")
    print(chat(sid, "Mă numesc Andrei și procesez facturi de la Mega Image."))

    print("\n--- Turn 2 ---")
    print(chat(sid, "Ce știi despre mine până acum?"))

    print("\n--- Turn 3 (demonstrează că PostgreSQL reține contextul) ---")
    print(chat(sid, "Rezumă conversația noastră în maxim 2 propoziții."))

    # Rulează scriptul a doua oară cu același `sid` — va încărca istoricul din DB.
