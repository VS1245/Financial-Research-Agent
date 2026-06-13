# pipeline.py
import asyncio
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

load_dotenv()

from agents import quant_graph_engine

async def chat():
    print("Financial Research Agent ready. Type your question or 'exit' to quit.")
    print("-" * 60)
    history = []
    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break

        history.append(HumanMessage(content=question))
        result = await quant_graph_engine.ainvoke({"messages": history})
        reply = result["messages"][-1]
        history = result["messages"]  # keep full history including tool messages
        print(f"\nAgent: {reply.content}")

if __name__ == "__main__":
    asyncio.run(chat())