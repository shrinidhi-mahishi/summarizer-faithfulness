# Summarizer + Faithfulness Gate

Summarize documents, then **fail closed** when the summary is not grounded in the source.

## Pipeline

1. Extractive sentence selection (TF-IDF centroid + diversity)  
2. Light abstractive polish (non-LLM rewrite for demo)  
3. Faithfulness gate: entity/number grounding + sentence support + unsupported numerics  

Toggle “inject hallucination” in the UI to demo a FAIL path.

## Quick start

```bash
cd summarizer-faithfulness
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8033
```

## Author

Shrinidhi Mahishi — Principal Data Scientist · NLP / GenAI eval
