"""Fetch a popularity figure for each test movie: English Wikipedia page views in 2025.

The movie names in the gold labels are Wikipedia article titles. Views are human
(non-bot) views of the article over the whole of 2025, after following redirects.

Run from the repo root:  PYTHONPATH=src python3 -m tp.popularity
Writes results/memorisation/pageviews.csv. Needs internet access.
"""

import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from tp.closed_book import TITLES
from tp.data import ROOT, load_gold

OUT = ROOT / "results" / "memorisation" / "pageviews.csv"
AGENT = {"User-Agent": "research-script/1.0"}
# Gold-label names that no longer lead to the film's own article.
ARTICLES = {
    "American Beauty (film)": "American Beauty (1999 film)",
    "Collateral Damage (film)": "Collateral Damage (2002 film)",
    "Moon (film)": "Moon (2009 film)",
    "The Talented Mr": "The Talented Mr. Ripley (film)",
}


def get(url, tries=6):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=AGENT)
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == tries - 1:
                raise
            time.sleep(int(error.headers.get("Retry-After", 15)) + 5)


def resolve(titles):
    """Follow redirects for all titles in one request.

    Returns {title: (article, problem)}; problem is "" or says why the article
    cannot be used (missing, or a disambiguation page).
    """
    url = ("https://en.wikipedia.org/w/api.php?action=query&redirects=1&format=json"
           "&prop=pageprops&ppprop=disambiguation&titles=" + urllib.parse.quote("|".join(titles)))
    query = get(url)["query"]
    moved = {r["from"]: r["to"] for r in query.get("normalized", []) + query.get("redirects", [])}
    problems = {}
    for page in query["pages"].values():
        if "missing" in page:
            problems[page["title"]] = "missing"
        elif "disambiguation" in page.get("pageprops", {}):
            problems[page["title"]] = "disambiguation page"
    resolved = {}
    for title in titles:
        article = title
        while article in moved:
            article = moved[article]
        resolved[title] = (article, problems.get(article, ""))
    return resolved


def views_2025(article):
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
           "all-access/user/" + urllib.parse.quote(article.replace(" ", "_"), safe="")
           + "/monthly/2025010100/2025123100")
    return sum(item["views"] for item in get(url)["items"])


def main():
    movies = sorted(load_gold())
    titles = {m: ARTICLES.get(m, TITLES.get(m, m)) for m in movies}
    resolved = resolve(list(titles.values()))
    rows = []
    for movie in movies:
        article, problem = resolved[titles[movie]]
        views = "" if problem else views_2025(article)
        rows.append({"movie": movie, "wikipedia_article": article, "views_2025": views,
                     "problem": problem})
        print(f"{movie:42s} {article:42s} {views} {problem}", flush=True)
        time.sleep(0.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
