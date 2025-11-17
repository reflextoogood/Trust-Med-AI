# test_live_reddit.py
from live_reddit import search_reddit_threads

if __name__ == "__main__":
    q = "type 2 diabetes metformin stomach pain"
    threads = search_reddit_threads(query=q, subreddit="diabetes", limit=3)

    print(f"Got {len(threads)} threads")
    for i, t in enumerate(threads, start=1):
        print(f"\n[{i}] {t['title']}")
        print(f"URL: {t['url']}")
        print(f"Snippet: {t['snippet']}")
