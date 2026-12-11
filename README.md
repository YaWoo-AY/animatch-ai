# AniMatch AI

A spoiler free anime recommender. Give it your public AniList or MyAnimeList username and it
suggests shows you have not seen, with the titles you liked that led to each pick.

**Live demo:** [https://animatch-ai.streamlit.app/]

![The page with the main list and a "deeper cuts" list side by side](docs/mainpage.png)

I built it to learn how to evaluate a recommender honestly, not only to make one. The main result
is mixed, and this page says so: on the full catalog it ties a popularity baseline, and it is
clearly better only once the most popular titles are taken out.

Not affiliated with AniList or MyAnimeList. A personal project, not a product.

## What it does

- Reads a public watchlist from AniList or MyAnimeList (official API, no login).
- Builds a taste profile from ratings, falling back to completed, watching and dropped status for
  the many titles people never rate. Unrated titles count, but with a cap, so hundreds of them
  cannot outvote a few deliberate high ratings.
- Hides everything you have already seen, counting a whole franchise as seen (all seasons, movies
  and OVAs), plus other versions of the same story.
- Ranks the rest by taste and shows each pick at its first entry, with the liked titles that
  explain it.
- Optionally writes one short sentence per pick with a language model, checked against the facts
  it was given (below).
- Shows no synopsis and no spoilerflagged tags. Filters: episode count, release year, community
  score.

## How it works

1. **Data.** The 5,000 most popular anime on AniList (TV, movie, ONA, OVA; adult titles excluded).
   4,869 have a synopsis and a release, and are grouped into 3,013 franchises from AniList's
   relation links.
2. **Vectors.** Each title is embedded (all-MiniLM-L6-v2) from its genres, non spoiler tags and
   synopsis, and stored in ChromaDB. A second representation is an IDF weighted genre and tag
   vector.
3. **Taste and scoring.** The method that ships is `minilm@center=1@knn=10@genre=1@pop=0.5@qual=2`:
   embeddings with the shared "typical anime" component removed, scored against the 10 nearest
   liked franchises, fused with the tag score, plus a popularity prior and a community score prior.
   Both weights are sliders on the page.
4. **Deeper cuts.** A toggle shows a second list with the most popular franchises left out.

```mermaid
flowchart LR
    subgraph offline["Offline build, run once"]
        A["fetch_anilist<br/>crawl top 5,000"] --> B["franchise<br/>3,013 franchises"]
        B --> C["build_index<br/>MiniLM into ChromaDB"]
        C --> D["export_runtime"]
        D --> E[("app_data/<br/>committed bundle")]
    end
    subgraph page["Hosted page, per request"]
        P["parsers<br/>AniList or MAL list"] --> T["taste<br/>weights from ratings"]
        T --> S["scoring<br/>center, kNN, tags, priors"]
        S --> R["recommend<br/>hide seen, filter, rank"]
        R --> X["explain<br/>checked sentence"]
        X --> APP["app.py<br/>Streamlit"]
    end
    E --> S
    C -. same scoring code .-> V["evaluate<br/>held-out users"]
```

The page reads only the committed bundle, so it needs neither ChromaDB nor an embedding model.
The evaluation runs offline through the same `scoring.py`, so the tested method is the shipped one.

## How I evaluated it

A recommender cannot be judged by eye on one profile, and my first attempts showed why: the first
version looked reasonable on my own list and scored almost no better than random.

**Test.** For each user, hide one franchise they rated 8 or higher, build the recommendation from
the rest, and see where the hidden franchise ranks among everything they have not seen. Recall@10 is
the share of hidden franchises that land in the top 10, averaged per user, with 95% intervals from
resampling users. Baselines: random, popularity, and a genre/tag vector.

**Users.** Three separate sets of 25 public AniList users, sampled from the recent-activity feed and
stored as ids and scores only. I compared methods on the first set (development). For each later
change I wrote down one configuration and a success rule first, committed it, then ran a set of
users that had not been used to choose it, once.

**Three views.** Popularity alone is a very strong baseline, because the hidden title is something
the user chose to watch and people mostly watch popular things. So I report the full catalog and
two views with the 300 or 1,000 most popular franchises removed, which asks whether the system finds
less obvious titles.

**Round 1** (second set of users): the first configuration, without a quality term. The result was
partial: clearly better than popularity with the 1,000 most popular titles removed (+9.8 pts), not
clearly different with the top 300 removed (+4.0 pts, interval -0.3 to +8.5), and not clearly different
on the full catalog (-1.9 pts, interval -9.1 to +5.2; 13.3% against 15.2% for popularity). The same
configuration was clearly worse than popularity on the full catalog on the third set of users.

**Round 2** (third set of users): I added a community score term (my own list had shown low scored
picks), tuned its weight on the development users and committed the choice and the rule. Recall@10:

![Recall@10 with 95% intervals by method and view](docs/results.png)

| View | Popularity | Community score alone | Round 1 configuration | Current (with quality term) |
|---|---|---|---|---|
| Top 1,000 removed (194 hidden) | 1.8% | 11.6% | 10.9% | 17.0% |
| Top 300 removed (404 hidden) | 4.5% | 3.0% | 6.9% | 10.8% |
| All franchises (500 hidden) | 15.8% | 8.2% | 8.4% | 15.8% |

Paired against the Round 1 configuration the current one is clearly better with the top 300 removed
(+3.9 pts [+0.7, +7.8]) and on all franchises (+7.4 pts [+4.2, +10.8]), and not clearly different with
the top 1,000 removed (+6.1 pts [-5.9, +19.0]), which met the adoption rule. Against popularity it is
a tie on the full catalog (+0.0 pts [-4.2, +3.8]) and clearly better with the top 300
(+6.3 pts) or the top 1,000 (+15.2 pts) removed. It is clearly better than community score alone in
two of the three views.

**What I learned**
- Text embeddings compared directly were about as good as random until I centered the vectors, and
  worse than random once popular titles were removed. Centering, a popularity prior and a quality prior
  mattered more than the choice of embedding model.
- Scoring by the nearest few liked titles looked best on one setting of K and poor on others. I did
  not trust the best of a dozen settings, and picked the configuration that held up in both tail
  views instead.
- The genre/tag vector alone was better than popularity when the 1,000 most popular titles were
  removed and clearly worse on the full catalog.
- Community score alone is a strong baseline once the very popular titles are removed: with the top
  1,000 removed it did as well as my first configuration.
- Retellings slipped through as "unseen": a 2012 OVA of a story I had just watched was recommended
  first, because AniList links them only as `ALTERNATIVE`. They are now hidden, which the evaluation
  above did not include.

## Limits

- The test measures finding things you already watched and loved, not whether a new recommendation
  would be enjoyed. It favors popular and well reviewed titles. It is a proxy for comparing versions.
- 25 users sampled from an activity feed favor people who update often. The tail views rest on a few
  hundred hidden titles, and some users contribute one or two.
- The community score term is rewarded by how the test is built: the hidden title is one the user rated
  highly, and community score predicts personal ratings. The test does not show that the picks are more
  enjoyable or more novel. With the quality weight at 0, low scored titles can appear.
- Only the top 5,000 titles, no shorts or specials, and no adult titles. About 8% of my own list's
  entries were not in the index.
- Related titles linked only as `OTHER`, and TV side stories, count as separate franchises, so a
  sequel can be recommended to someone who liked the first series.
- The optional one sentence explanations are checked for what they name, not for tone or
  usefulness, and a spoiler that is not in my spoiler tag list would pass.
- Explanations go through a free hosted model with rate limits, so the hosted page sometimes falls
  back to a plain template sentence.
- Explanation sentences were reviewed by hand once, by me, on 24 sentences. Two rules came out of
  that review (below) and were tuned on the same sentences, so they are untested on new ones.

## Explanations

Each pick can get one sentence saying why it fits, written by a language model. The model is given
only the pick's genres and tags and the ones it shares with your liked titles, never a synopsis or
a spoiler flagged tag, and must mark every title and attribute it uses so code can check them.
A sentence that names a title or attribute that was not supplied, mentions another title, includes
a spoiler flagged tag or uses a stray number is thrown away and replaced by a plain template built
from the same facts. Nothing unchecked is shown.

On 10 development users (100 picks) with the current rules: 34 picks were weak matches and got the
plain template without a model call; of the 66 sent to the model, 51 sentences passed the check
(77%) and 15 were replaced by the template. Reasons for replacement (one sentence can have more than
one): 12 mood or quality words not in the facts, 3 another catalog title, 1 spoiler-flagged term.
So 51 of 100 shown sentences are model written and the other 49 are templates. An earlier version
without the mood word rule and the weak match rule passed 98 of 100, but that figure is not
comparable: it counted weak matches too and let through the sentences the review below found
misleading. The check limits what can be claimed, not whether the sentence is good, and it only
knows the spoiler terms in my list.

I also read 24 of the sentences myself and labelled each as useful, generic or misleading. 8 were
misleading, and 6 of those 8 were for picks whose closest liked title was only a weak match
(similarity below 0.25), where the model tended to invent a stronger link. So those picks now get a
plain template ("A loose match: shares ... with ...") with no model call, and a short list of mood
and style words that the model cannot know ("dark", "epic", "stylized") is rejected unless it is one
of the pick's own tags. I set both rules after reading those 24 sentences, so they have not yet been
tested on new ones.

`python src/eval_explanations.py --users-dir data/eval_users` reproduces the measurement
(needs an `LLM_API_KEY`). `python src/review_explanations.py` exports sentences for a hand review
(A useful, B generic but true, C misleading) and summarizes the labels.

## Run it

The deployed bundle is committed, so the page runs from a clean checkout:

```
pip install -r requirements.txt
streamlit run app.py
```

Command line, and the whole pipeline (needs `requirements-dev.txt`):

```
python src/recommend.py anilist <username> --skip-popular 300
python src/fetch_anilist.py --pages 100    # crawl
python src/franchise.py                    # group into franchises
python src/build_index.py                  # embed into ChromaDB
python src/export_runtime.py               # write app_data/ for the page
python src/evaluate.py --methods popularity quality minilm@center=1@knn=10@genre=1@pop=0.5@qual=2
pytest
python src/plot_results.py                 # redraw docs/results.png (needs matplotlib)
```

Explanations need `LLM_API_KEY` (any OpenAI compatible provider; the default is Groq's free tier).
MyAnimeList lists need a free client ID in `MAL_CLIENT_ID` (environment or `.env`; a Streamlit
secret when hosted). AniList needs no key. Never commit either; `.env` is git-ignored.

The tests (`pytest`) need only numpy, requests and pytest, and run in CI on every push. They
include a smoke test that loads the committed `app_data/` bundle and ranks a made-up list end to end,
the same path the hosted page takes. `pyproject.toml` holds the pytest and ruff settings
(`ruff check .`).

## Data and privacy

Anime data and cover images come from AniList. A watchlist is cached briefly so the page does not
refetch it, and nothing is logged. The evaluation users are anonymous ids and scores, kept out of
the repository, and the results files contain aggregate numbers only. AniList's terms prohibit mass
collection, so the user sample is small on purpose.

## More

- [NOTES.md](NOTES.md): a dated log of what I did, what failed and what surprised me.
- [DECISIONS.md](DECISIONS.md): each design choice with its reason and cost, including the
  evaluation protocol and the success rule written before the test run.
- `results/`: the evaluation outputs.

## Licence

MIT, see [LICENSE](LICENSE). Anime metadata and images belong to AniList and the rights holders.
