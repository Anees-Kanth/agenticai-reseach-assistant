"""
tools.py - API Tool Functions
These are plain Python functions — LangGraph nodes call them directly.
Each function talks to a real external API.

APIs used:
  1. Wikipedia REST API — free, no key needed
  2. NewsAPI           — free key at https://newsapi.org
"""

import os
import requests
from logger import get_logger
from dotenv import load_dotenv

load_dotenv()  # loads keys from .env into os.getenv()


logger = get_logger("Tools")

WIKIPEDIA_API = "https://en.wikipedia.org/api/rest_v1/page/summary"
NEWS_API_URL   = "https://newsapi.org/v2/everything"
NEWS_API_KEY   = os.getenv("NEWS_API_KEY")

# Wikipedia requires a User-Agent header, otherwise it returns 403
WIKIPEDIA_HEADERS = {
    "User-Agent": "ResearchAssistantDemo/1.0 (educational project)"
}



def search_wikipedia(topic: str) -> dict:
    """
    Tool 1: Fetch a topic summary from the Wikipedia REST API.
    Returns: { title, extract, url } or { error }
    """
    logger.info(f"[Tool Call] search_wikipedia(topic='{topic}')")

    url = f"{WIKIPEDIA_API}/{topic.strip().replace(' ', '_')}"

    try:
        response = requests.get(url, headers=WIKIPEDIA_HEADERS, timeout=10)
        logger.debug(f"Wikipedia status: {response.status_code}")

        if response.status_code == 200:
            data = response.json()
            result = {
                "title":   data.get("title", topic),
                "extract": data.get("extract", ""),
                "url":     data.get("content_urls", {}).get("desktop", {}).get("page", "")
            }
            logger.info(f"[Tool Result] Wikipedia: {len(result['extract'])} chars for '{topic}'")
            return result

        elif response.status_code == 404:
            logger.warning(f"Wikipedia: '{topic}' not found")
            return {"error": f"Topic '{topic}' not found on Wikipedia."}

        else:
            return {"error": f"Wikipedia API error: status {response.status_code}"}

    except requests.exceptions.Timeout:
        logger.error("Wikipedia request timed out")
        return {"error": "Wikipedia request timed out."}

    except requests.exceptions.ConnectionError:
        logger.error("Could not connect to Wikipedia")
        return {"error": "Could not connect to Wikipedia."}


def fetch_news(topic: str, max_results: int = 3) -> dict:
    """
    Tool 2: Fetch the latest news headlines for a topic via NewsAPI.
    Returns: { articles: [ {title, source, url} ] } or { error }

  
    """
    logger.info(f"[Tool Call] fetch_news(topic='{topic}', max_results={max_results})")

    if not NEWS_API_KEY:
        logger.warning("NEWS_API_KEY not set — skipping news fetch")
        return {"error": "NEWS_API_KEY not set. Get a free key at https://newsapi.org"}

    params = {
        "q":        topic,
        "pageSize": max_results,
        "sortBy":   "publishedAt",
        "language": "en",
        "apiKey":   NEWS_API_KEY,
    }

    try:
        response = requests.get(NEWS_API_URL, params=params, timeout=10)
        logger.debug(f"NewsAPI status: {response.status_code}")

        if response.status_code == 200:
            articles = response.json().get("articles", [])
            if not articles:
                return {"error": f"No recent news found for '{topic}'."}

            results = [
                {
                    "title":  a.get("title", "No title"),
                    "source": a.get("source", {}).get("name", "Unknown"),
                    "url":    a.get("url", ""),
                }
                for a in articles
            ]
            logger.info(f"[Tool Result] NewsAPI: {len(results)} articles for '{topic}'")
            return {"articles": results}

        elif response.status_code == 401:
            return {"error": "Invalid NEWS_API_KEY."}

        elif response.status_code == 429:
            return {"error": "NewsAPI rate limit hit. Please wait."}

        else:
            return {"error": f"NewsAPI error: status {response.status_code}"}

    except requests.exceptions.Timeout:
        logger.error("NewsAPI request timed out")
        return {"error": "NewsAPI request timed out."}

    except requests.exceptions.ConnectionError:
        logger.error("Could not connect to NewsAPI")
        return {"error": "Could not connect to NewsAPI."}