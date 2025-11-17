import json

def load_krt_patterns(path="krt_patterns.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def detect_krt_in_text(text, patterns):
    text_l = text.lower()
    hits = []
    for krt_id, rule in patterns.items():
        must = [w.lower() for w in rule.get("must_contain_any", [])]
        also = [w.lower() for w in rule.get("also_contain_any", [])]
        if must and not any(w in text_l for w in must):
            continue
        if also and not any(w in text_l for w in also):
            continue
        hits.append(krt_id)
    return hits

def tag_posts(
    posts_path="t2d_reddit_threads.jsonl",
    out_path="t2d_reddit_threads_tagged.jsonl",
    patterns_path="krt_patterns.json",
):
    patterns = load_krt_patterns(patterns_path)
    total = 0
    with open(posts_path, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            post = json.loads(line)
            text = post.get("text", "")
            krt_hits = detect_krt_in_text(text, patterns)
            post["krt_ids"] = krt_hits
            fout.write(json.dumps(post, ensure_ascii=False) + "\n")
    print(f"Tagged {total} posts and wrote to {out_path}")

if __name__ == "__main__":
    tag_posts()
