# Testing the Baseline and Improved RAG Agents

This folder contains two RAG implementations. The web application runs one implementation at a time. Select it in `web_app.py` by changing both the `RAGGenerator` import and the method called in the search route.

## Implementations

| Version | Module | Method | Prompt and retrieved context |
| --- | --- | --- | --- |
| Baseline | `rag_baseline.py` | `generate_response1` | Prompt is defined in the Python file. Each retrieved result contributes its PID and title. |
| Improved | `rag.py` | `generate_response` | Prompt settings and product fields are loaded from `rag_prompt.yaml`. It includes fields such as price, discount, rating, and description. |

Both methods currently return a response string, which is what the results template displays.

## Select the baseline

In `web_app.py`, use this import:

```python
from myapp.generation.rag_baseline import RAGGenerator
```

In the `/search` route, call:

```python
rag_response = rag_generator.generate_response1(search_query, output.results)
```

## Select the improved version

In `web_app.py`, use this import:

```python
from myapp.generation.rag import RAGGenerator
```

In the `/search` route, call:

```python
rag_response = rag_generator.generate_response(search_query, output.results)
```

Keep the import and method call matched. The classes intentionally expose different method names; mixing a module and method from different versions raises `AttributeError`.

## Compare results

1. Choose one version by setting the matching import and method call above.
2. Restart Flask so it loads the selected implementation.
3. Run the same search query with the same search and availability settings.
4. Record the generated answer and repeat with the other version.

The retrieval pipeline is shared, but the prompts and product context differ by design. The baseline receives only PID and title; the improved version uses the field list and instructions in `rag_prompt.yaml`. To compare outputs consistently, keep the query, retrieval settings, `GROQ_MODEL`, and retrieved result ordering unchanged.

## Shared configuration

Both versions read `GROQ_API_KEY` and `GROQ_MODEL` from the environment (normally `.env`). Keep credentials in `.env`, never in this README or source control. The improved version also reads its prompt configuration from `rag_prompt.yaml`; the baseline does not use that YAML file.
