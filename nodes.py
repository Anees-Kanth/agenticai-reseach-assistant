"""
nodes.py - LangGraph Node Functions
Demonstrates: Tool Use, Multi-step Reasoning, Memory, Orchestration

In LangGraph, each node is a plain Python function that:
  - Receives the full AgentState
  - Does one focused job
  - Returns a dict of only the fields it wants to update

The graph wires these nodes together — that IS the orchestration.

Nodes defined here:
  1. check_memory_node   -> return cached result if seen before
  2. wikipedia_node      -> call Wikipedia API tool
  3. summarize_node      -> call OpenAI LLM to summarize
  4. news_node           -> call NewsAPI tool
  5. save_memory_node    -> persist full formatted output to memory
  6. format_output_node  -> build the final formatted string
"""

import os
import openai
from dotenv import load_dotenv
from state import AgentState
from tools import search_wikipedia, fetch_news
from logger import get_logger

load_dotenv()

logger = get_logger("Nodes")


def get_llm_client():
    """
    Create the OpenAI client lazily — only when actually needed.
    This avoids a crash at import time if the key is not set yet.
    """
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise EnvironmentError(
            "\n\nOPENAI_API_KEY is not set!\n"
            "Add it to your .env file:\n"
            "  OPENAI_API_KEY=sk-your-key-here\n"
        )
    return openai.OpenAI(api_key=key)


# -- Node 1 ------------------------------------------------------------------

def check_memory_node(state: AgentState) -> dict:
    """
    Check if we have already researched this topic.
    If yes, write the cached final output directly to state
    so format_output_node simply returns it as-is.
    """
    logger.info("Node 1 | check_memory — looking up topic in memory store")

    topic  = state["topic"]
    memory = state.get("memory_store", {})
    cached = memory.get(topic.lower())

    if cached:
        logger.info(f"Memory HIT for '{topic}' — will skip all API calls")
        # Store the full cached output — format_output_node will return it
        return {"cached_output": cached}

    logger.info(f"Memory MISS for '{topic}' — proceeding to Wikipedia")
    return {"cached_output": ""}


# -- Node 2 ------------------------------------------------------------------

def wikipedia_node(state: AgentState) -> dict:
    """
    Call the Wikipedia REST API tool and store the result in state.
    If an error occurs, write it to state['error'] so the conditional
    edge in the graph short-circuits to format_output_node.
    """
    logger.info("Node 2 | wikipedia — calling search_wikipedia tool")

    result = search_wikipedia(state["topic"])

    if "error" in result:
        logger.warning(f"Wikipedia tool error: {result['error']}")
        return {"error": result["error"]}

    return {
        "wiki_title":   result["title"],
        "wiki_extract": result["extract"],
        "wiki_url":     result["url"],
        "error":        "",
    }


# -- Node 3 ------------------------------------------------------------------

def summarize_node(state: AgentState) -> dict:
    """
    Send the raw Wikipedia text to the OpenAI LLM and get a clean summary.
    This is the multi-step reasoning step — the LLM reads and condenses.
    """
    logger.info("Node 3 | summarize — calling OpenAI LLM")

    prompt = (
        f"You are a helpful research assistant. "
        f"Summarize the following text about '{state['wiki_title']}' "
        f"in 2-3 clear sentences for a non-expert reader. Be concise.\n\n"
        f"Text:\n{state['wiki_extract'][:2000]}"
    )

    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.5,
        )
        summary = response.choices[0].message.content.strip()
        logger.info(f"LLM summary generated ({len(summary)} chars)")
        return {"summary": summary}

    except EnvironmentError as e:
        logger.error(str(e))
        return {"summary": "[Error: OPENAI_API_KEY not set]"}

    except openai.AuthenticationError:
        logger.error("Invalid OpenAI API key")
        return {"summary": "[Error: Invalid OPENAI_API_KEY]"}

    except openai.RateLimitError:
        logger.error("OpenAI rate limit hit")
        return {"summary": "[Error: OpenAI rate limit reached]"}

    except Exception as e:
        logger.error(f"LLM error: {e}")
        return {"summary": f"[Error: {str(e)}]"}


# -- Node 4 ------------------------------------------------------------------

def news_node(state: AgentState) -> dict:
    """
    Fetch the latest news headlines for the topic via NewsAPI.
    Non-fatal — if it fails, articles stays empty and the graph continues.
    """
    logger.info("Node 4 | news — calling fetch_news tool (NewsAPI)")

    result = fetch_news(state["topic"], max_results=3)

    if "error" in result:
        logger.warning(f"News tool warning: {result['error']}")
        return {"articles": []}

    return {"articles": result["articles"]}


# -- Node 5 ------------------------------------------------------------------

def save_memory_node(state: AgentState) -> dict:
    """
    Save the fully formatted output to memory so repeat queries
    get the exact same response instantly without any API calls.
    """
    logger.info("Node 5 | save_memory — persisting result to memory store")

    # Build the output string here so we can cache it
    output = (
        f"Topic:     {state.get('wiki_title', state['topic'])}\n"
        f"Summary:   {state.get('summary', '')}\n"
        f"Wikipedia: {state.get('wiki_url', '')}\n"
    )

    articles = state.get("articles", [])
    if articles:
        output += "\nLatest News Headlines:\n"
        for i, article in enumerate(articles, start=1):
            output += f"  {i}. [{article['source']}] {article['title']}\n"
            output += f"     {article['url']}\n"
    else:
        output += "\nNo recent news found for this topic.\n"

    # Save full output to memory store
    updated_memory = dict(state.get("memory_store", {}))
    updated_memory[state["topic"].lower()] = output

    logger.debug(f"Memory now has {len(updated_memory)} topic(s): {list(updated_memory.keys())}")
    return {
        "memory_store":  updated_memory,
        "final_output":  output,         # also set it so format_output_node just passes it through
    }


# -- Node 6 ------------------------------------------------------------------

def format_output_node(state: AgentState) -> dict:
    """
    Return the final output to the user.

    Three cases:
      - Error from Wikipedia   -> show the error message
      - Cache hit              -> return cached_output directly
      - Normal flow            -> final_output already set by save_memory_node
    """
    logger.info("Node 6 | format_output — building final response")

    # Case 1: Wikipedia (or other) error
    if state.get("error"):
        output = f"Sorry, I could not complete the research.\nReason: {state['error']}"
        return {"final_output": output}

    # Case 2: Cache hit — cached_output was set by check_memory_node
    if state.get("cached_output"):
        logger.info("Returning cached output from memory")
        return {"final_output": f"[From Memory]\n{state['cached_output']}"}

    # Case 3: Normal flow — final_output already built by save_memory_node
    return {"final_output": state.get("final_output", "No output generated.")}