# Lab 4 — Skill India: Personalized Learning Pathways

**Objective:** Chatbot that uses a **knowledge graph** (job ↔ skill ↔ upskilling program) plus **RAG-style retrieval** and **GPT-2** to recommend learning paths and highlight skill gaps.

**Author:** Nabila Tajrin Bristy (PRN 1262243611), PGD AI&ML, MIT WPU  
Workshop on Generative AI & LLM — 06.10.2024

## Architecture (from lab)

1. Seed career/skill/program data (graph nodes & relationships)
2. Query graph for required skills and programs for a target role
3. Compare with user-stated skills → skill gaps
4. Build a retrieval context → GPT-2 generates natural-language advice

**Graph model**

| Node | Examples |
|------|----------|
| `Profession` / `Job` | Data Scientist, ML Engineer |
| `Skill` | Python, Deep Learning |
| `UpskillingProgram` | Coursera ML, Deep Learning Specialization |

| Relationship | Meaning |
|--------------|---------|
| `REQUIRES` | Job/Profession → Skill |
| `OFFERS` / `HAS_PROGRAM` | Program → Skill |

## Files

| File | Role |
|------|------|
| `seed_data.json` | Sample jobs, skills, programs (demo graph) |
| `graph_store.py` | In-memory graph + optional Neo4j load |
| `chatbot.py` | Skill-gap + program recommend + GPT-2 response |
| `requirements.txt` | Dependencies |

Neo4j is **optional**. Without it, the in-memory graph from `seed_data.json` is used so the lab runs offline.

## Setup

```bash
cd 06-skill-india-learning-pathways
pip install -r requirements.txt
```

Optional Neo4j:

```bash
export NEO4J_URI=bolt://localhost:7687
export NEO4J_USER=neo4j
export NEO4J_PASSWORD=yourpassword
```

## Run

```bash
python chatbot.py
# or one-shot:
python chatbot.py --role "Data Scientist" --skills "Python,SQL"
```

First GPT-2 run downloads the Hugging Face model (`gpt2`).

## Notes

- Demo seed data is illustrative (Skill India–style mapping), not live government scrape.
- Production would scrape program catalogs into Neo4j and use a stronger LLM.
