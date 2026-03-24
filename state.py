"""
state.py - Shared Agent State
Demonstrates: Memory / State concept in LangGraph

"""

from typing import TypedDict


class AgentState(TypedDict):
    """
    The single shared state object that flows through every node in the graph.


    """

    topic: str                  # The user's original query

  
    wiki_title:   str          
    wiki_extract: str          
    wiki_url:     str           
    summary:      str           
    articles:     list 
    cached_output: str          
    final_output: str           
    error:        str           

    # --- Memory (persists across graph runs) ---
    memory_store: dict          