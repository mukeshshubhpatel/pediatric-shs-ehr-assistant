# Pediatric Secondhand-Smoke EHR Assistant

## Summary

**The problem:** Children exposed to secondhand smoke suffer more asthma, ear infections and ED visits. Clinicians rarely have time to spot the highest-risk families, and parents need practical, personalised guidance.

**What this project does:** A prototype that links (synthetic) pediatric health records to two tools. One is a parent chatbot that gives evidence-based advice tailored to the child. The other is a clinician dashboard that ranks high-risk children, summarises each record with an LLM, predicts risk with a machine-learning model, and suggests interventions and follow-up.

**Built with:** Python, Flask, React, OpenAI (gpt-4o-mini), Pinecone, scikit-learn (Random Forest).

A full-stack prototype that connects pediatric EHR data with an LLM + RAG assistant for
**secondhand-smoke (SHS) exposure in children**. It serves two users:

- **Parents:** a chatbot that answers questions about protecting their child from smoke,
  grounded in a curated evidence base and, when linked, the child's own record.
- **Clinicians:** a dashboard that flags high-risk children, summarises each record, predicts
  exposure-related risk, and suggests interventions and follow-up.

> Research prototype. Uses **synthetic** patient data only. Not for clinical use.

## Architecture

```
React frontend (Chatbot · ClinicianDashboard · EHRSync)
        │  REST (api.js)
        ▼
Flask API (backend/app.py, port 5000)
  ├─ rag_chain.py          parent chat + clinician queries (retrieve → generate)
  ├─ llm_service.py        OpenAI (gpt-4o-mini): parent answers, clinician summaries,
  │                        care plans, red-flag alerts
  ├─ vector_db.py          Pinecone: index EHR records, similar-case & semantic search
  ├─ prediction_service.py Random Forest risk model (scikit-learn)
  ├─ ehr_processor.py      loads and cleans the pediatric EHR file
  └─ clinician_tools.py    dashboard stats, high-risk list, interventions, report export
```

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Health check |
| POST | `/api/parent/chat` | Parent chatbot (RAG answer, optionally personalised by MRN) |
| GET | `/api/clinician/dashboard` | Cohort statistics |
| GET | `/api/clinician/high-risk` | High-risk patient list |
| GET | `/api/clinician/patient/<mrn>` | LLM summary for one patient |
| POST | `/api/ehr/search` | Semantic search over indexed records |
| GET | `/api/ehr/predict/<mrn>` | Risk prediction |
| POST | `/api/ehr/index` | Index EHR records into Pinecone |
| GET | `/api/ehr/intervention/<mrn>` | Intervention recommendations |
| GET | `/api/ehr/export` | Export a report |

## Data

`Pediatric_ehr.csv` holds 64 **synthetic** pediatric records (`PEDS-001`…). Fields cover
vitals, SHS exposure type and source (e.g. a grandparent smoking indoors), household pack-years,
chief complaint, ICD-10 codes, medications, labs, spirometry (FEV1/FVC), ED visits,
hospitalisations, assessment, plan and risk level.

## Run locally

```bash
# Backend
cd backend
pip install -r requirements.txt
cp ../.env.example .env   # then add OPENAI_API_KEY and PINECONE_API_KEY
python app.py             # http://localhost:5000

# Frontend
cd frontend
npm install
npm start                 # http://localhost:3000
```

Required environment variables: `OPENAI_API_KEY`, `PINECONE_API_KEY`, and optionally
`PINECONE_INDEX_NAME`, `OPENAI_MODEL`, `EMBEDDING_MODEL`. Never commit `.env`.

## Related work

- [SHS-cessation-openai](https://github.com/mukeshshubhpatel/SHS-cessation-openai): the public parent-facing chatbot
- [shs-knowledge-base-ingestion](https://github.com/mukeshshubhpatel/shs-knowledge-base-ingestion): builds the evidence base

## Author

**Mukesh Kumar Patel** — [Portfolio](https://mukeshshubhpatel.github.io/Website/) ·
[LinkedIn](https://www.linkedin.com/in/mukesh-patel-413765154/)
