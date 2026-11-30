# Part 4: RAG, User Interface, and Web Analytics

## Run the web application
Python versions used for verification: **3.11** and **3.12**. From the repository root:

```bash
pip install -r requirements.txt
copy .env.example .env        # Linux/Mac: cp .env.example .env
python web_app.py
```

Open [http://127.0.0.1:8088/](http://127.0.0.1:8088/) when `Running on http://127.0.0.1:8088` appears (the first start
takes some seconds). Add your `GROQ_API_KEY` in `.env` to get the AI summary; without it the search still works.
`GROQ_MODEL` in `.env` selects the Groq model used by both RAG versions. The model used in the report is
`openai/gpt-oss-20b` (OpenAI's open-weight model served by Groq, it only needs the Groq API key).

## User Interface
- `web_search.py`: search engine of the web app. `WebSearchEngine` builds the Part 3 index once at start-up, and
  `search()` receives the query and returns the ranked products (Custom, BM25 or TF-IDF).
- `optimization_check.py`: checks that the faster Part 4 BM25 / custom ranking gives the same ranking as Part 3 and
  compares their times. Also checks tf-idf run time. Run it with `python project_progress/part_4/optimization_check.py`.

The template files `web_app.py`, `myapp/search/search_engine.py`, `templates/` and `static/styles/custom.css` were
adapted to use this search engine. In the search page you can choose the **ranking method** and filter
**only in stock** products.

## RAG
The AI summary of the results page is generated in `myapp/generation`:
- `rag.py` + `rag_prompt.yaml`: improved version, used by the web app. The prompt includes price, discount, rating
  and description of the retrieved products.
- `rag_baseline.py`: baseline version of the template, kept to compare both in the report.

See [`myapp/generation/README.md`](../../myapp/generation/README.md) to switch between the two versions.

## Web Analytics
The analytics code is in `myapp/analytics`:
- `analytics_data.py`: in-memory star schema (Session, Request, Query and Click tables) and the functions that save
  the data (user agent parsing, location from the IP, missions).
- `dashboard.py`: computes the KPIs and charts of the dashboard.
- `simulation.py`: generates simulated traffic (fixed seed) to fill the dashboard.

`web_app.py` records every request, search and click (including dwell time and clicks to the original website).

Open [http://127.0.0.1:8088/dashboard](http://127.0.0.1:8088/dashboard) to see the dashboard. Press
**Generate simulated data** to add the simulated visits and **Export data (JSON)** to download all the tables.
Data is kept in memory, so it is lost when the server restarts.
