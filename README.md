# Information Retrieval and Web Analytics (IRWA) - Final Project

<table>
  <tr>
    <td style="vertical-align: top;">
      <img src="static/image.png" alt="Project Logo"/>
    </td>
    <td style="vertical-align: top;">
      Search engine with web analytics over a collection of fashion products (Flipkart dataset).
      Parts 1 to 3 (preprocessing and EDA, indexing and evaluation, ranking) are in <code>project_progress</code>,
      and Part 4 is a web application implemented with Python and Flask.
    </td>
  </tr>
</table>

----
## Project Structure

```
/IRWA_project
├── myapp                    # Main application logic
│   ├── search
│   │   ├── load_corpus.py   # Loads the corpus for the web app
│   │   ├── objects.py       # Document and result objects of the web app
│   │   └── search_engine.py # Search engine used by the web app
│   ├── analytics            # Web analytics (Part 4): data model, dashboard and simulated traffic
│   ├── generation           # RAG (Part 4): rag.py + rag_prompt.yaml (improved), rag_baseline.py (baseline)
│   └── core                 # Utilities
├── templates                # HTML templates for the Flask application
├── static                   # Static assets (images, CSS)
├── data                     # Dataset, processed dataset (Part 1) and validation labels
├── project_progress         # Solutions of Parts 1 to 4 (code and README of each part)
│   ├── part_1
│   ├── part_2
│   ├── part_3
│   └── part_4               # Search engine of the web app and README of Part 4 (UI, RAG, Web Analytics)
├── config.yaml              # Paths, indexed fields, test and validation queries
├── .env.example             # Example of environment variables (copy it to .env)
├── .gitignore
├── LICENSE
├── requirements.txt         # Python dependencies
├── web_app.py               # Main Flask application
└── README.md
```

----
## Setting up the Python environment (only the first time)

From the root of the project, create and activate a virtual environment and install the dependencies:
```bash
python3 -m venv irwa_venv
source irwa_venv/bin/activate        # Windows: irwa_venv\Scripts\activate.bat
pip install -r requirements.txt
```

If you add new packages, update `requirements.txt` with:
```bash
pip freeze > requirements.txt
```

## Usage

0. Put the dataset `fashion_products_dataset.json` in the `data` folder. The validation labels
   (`validation_labels.csv` and `validation2_labels.csv`) are already in the repository.
1. Copy `.env.example` to `.env` and add your Groq API key (free at [console.groq.com](https://console.groq.com/keys)).
   `.env` is in `.gitignore` and must never be uploaded. Without a valid key the web works, but without the AI summary.
2. Parts 1, 2 and 3 are in `project_progress`. Each part has a `README.md` that explains how to reproduce the results.
   - **Part 1**: `project_progress/part_1/eda.ipynb` creates `data/processed_fashion_products.json` the first time and runs the EDA.
   - **Part 2**: `python project_progress/part_2/main.py` builds the index, runs the test queries and computes the evaluation
     metrics. `project_progress/part_2/report_enrichment.ipynb` computes all the tables and figures of the report.
   - **Part 3**: `python project_progress/part_3/main.py`.
3. Part 4 (web application) uses the search engine in `project_progress/part_4/web_search.py`
   (see `project_progress/part_4/README.md` for the options). It is started with:
```bash
python web_app.py
```
   and opened in the browser at [http://127.0.0.1:8088/](http://127.0.0.1:8088/).
   - **User Interface**: search page, results page (with the AI summary) and product details page.
     `python project_progress/part_4/optimization_check.py` compares the ranking times with Part 3.
   - **RAG**: the improved version (`myapp/generation/rag.py`) is used by default. To compare it with the baseline,
     see `myapp/generation/README.md`.
   - **Web Analytics**: dashboard at [http://127.0.0.1:8088/dashboard](http://127.0.0.1:8088/dashboard)
     (buttons to generate simulated data and to export the data as JSON). Data is kept in memory.

## Attribution
The repository structure and the web application are adapted from the
[IRWA Final Project template](https://github.com/trokhymovych/irwa-search-engine).
