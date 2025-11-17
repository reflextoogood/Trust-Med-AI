# live_reddit.py
import requests
from typing import List, Dict

REDDIT_BASE = "https://www.reddit.com"


def search_reddit_threads(
    query: str,
    subreddit: str | None = None,
    limit: int = 5,
    sort: str = "relevance",
) -> List[Dict]:
    """
    Lightweight, unauthenticated Reddit search using public JSON.

    NOTE: For a real production system, you'd probably switch to the official
    Reddit API + OAuth, but this is fine for class/demo purposes.
    """
    if subreddit:
        url = f"{REDDIT_BASE}/r/{subreddit}/search.json"
        params = {
            "q": query,
            "restrict_sr": "on",
            "sort": sort,
            "limit": limit,
        }
    else:
        url = f"{REDDIT_BASE}/search.json"
        params = {
            "q": query,
            "sort": sort,
            "limit": limit,
        }

    headers = {
        # IMPORTANT: Reddit really wants a non-generic user agent
        "User-Agent": "TrustMedBot/0.1 (by u/example_user_for_class)"
    }

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        print(f"[live_reddit] Error fetching threads: {e}")
        return []

    data = resp.json()
    children = data.get("data", {}).get("children", [])
    results: List[Dict] = []

    for child in children:
        post = child.get("data", {})
        title = post.get("title", "")
        permalink = post.get("permalink", "")
        url_full = REDDIT_BASE + permalink if permalink else None
        selftext = post.get("selftext", "")

        snippet = selftext[:400] + ("..." if len(selftext) > 400 else "")

        results.append(
            {
                "title": title,
                "url": url_full,
                "snippet": snippet,
            }
        )

    return results
