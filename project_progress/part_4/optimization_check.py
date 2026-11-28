"""Part 4.1 - Checks the optimizations of the search engine (used in the report)."""
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from project_progress.part_3.indexing_p3 import (conjunctive_search, rank_documents_tfidf,
                                                 rank_documents_bm25, rank_documents_custom)
from project_progress.part_4.web_search import WebSearchEngine, rank_documents_bm25_fast, rank_documents_custom_fast

queries = ['women cotton printed kurta', 'men black leather jacket', 'men tshirt', 'women']

engine = WebSearchEngine()

print('\nQuery | docs | TF-IDF (ms) | BM25 P3 (ms) | BM25 P4 (ms) | Custom P3 (ms) | Custom P4 (ms) | same ranking')
for query in queries:
    terms = engine.preprocessor.preprocess_text(query)
    docs = conjunctive_search(terms, engine.index)

    # TF-IDF (Part 3, not changed)
    start = time.perf_counter()
    rank_documents_tfidf(terms, docs, engine.index, engine.tf, engine.idf)
    time_tfidf = (time.perf_counter() - start) * 1000

    # BM25 Part 3
    start = time.perf_counter()
    bm25_p3 = rank_documents_bm25(terms, docs, engine.index, engine.tf_raw, engine.df, engine.N,
                                  engine.doc_lengths, engine.avgdl)
    time_bm25_p3 = (time.perf_counter() - start) * 1000

    # BM25 Part 4
    start = time.perf_counter()
    bm25_p4 = rank_documents_bm25_fast(terms, docs, engine.tf_by_doc, engine.df, engine.N,
                                       engine.doc_lengths, engine.avgdl)
    time_bm25_p4 = (time.perf_counter() - start) * 1000

    # Custom Part 3
    start = time.perf_counter()
    custom_p3 = rank_documents_custom(terms, docs, engine.index, engine.tf_raw, engine.df, engine.N,
                                      engine.doc_lengths, engine.avgdl, engine.product_id_info)
    time_custom_p3 = (time.perf_counter() - start) * 1000

    # Custom Part 4
    start = time.perf_counter()
    custom_p4 = rank_documents_custom_fast(terms, docs, engine.tf_by_doc, engine.df, engine.N,
                                           engine.doc_lengths, engine.avgdl, engine.product_id_info)
    time_custom_p4 = (time.perf_counter() - start) * 1000

    # same products in the same order (we compare only the pids)
    same_bm25 = [pid for score, pid in bm25_p3] == [pid for score, pid in bm25_p4]
    same_custom = [pid for score, pid in custom_p3] == [pid for score, pid in custom_p4]

    print(f'{query} | {len(docs)} | {time_tfidf:.1f} | {time_bm25_p3:.1f} | {time_bm25_p4:.1f} | '
          f'{time_custom_p3:.1f} | {time_custom_p4:.1f} | {same_bm25 and same_custom}')
