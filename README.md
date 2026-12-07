# Launch: College Career Launch Agent

Launch is an AI career coach for college students. It turns a student's resume, coursework,
experience and target roles into a clear career direction: role matches, skill gaps, tailored
resume bullets, STAR interview stories, networking questions and a semester-by-semester plan.

The resume and course list in `rag_docs/` belong to a **fictional sample student**, not a real person.

## How it works

- **Agent** (`CareerAgent.py`): a LangChain agent on `gpt-4o-mini` with a system prompt,
  conversation memory and four tools. Before each question, it retrieves the most relevant
  document chunks (RAG) and adds them to the prompt.
- **Tools** (`Career_Tools.py`):
  | Tool | Type | What it does |
  |---|---|---|
  | `search_jobs` | Adzuna API | Current postings by title and city: title, company, salary range |
  | `get_occupation_skills` | O*NET Web Services | The most important skills and technology skills for an occupation |
  | `skill_gap` | Python | Compares the student's skills with required skills: matched, missing, match % |
  | `build_semester_plan` | Python (pandas) | Maps missing skills to courses, clubs and certifications from `tool_files/skill_resources.csv` and lays them out by semester |
- **RAG** (`build_index.py`): loads the files in `rag_docs/` (sample resume and courses,
  job descriptions, career center resume and STAR guides, Occupational Outlook Handbook profiles),
  splits them into 800-character chunks with 100 characters of overlap, embeds them with OpenAI
  and saves a FAISS index in `faiss_index/`. The agent retrieves up to 4 chunks per question and
  drops chunks that are too far from the question.
- **App** (`CareerApp.py`): Streamlit interface with a chat tab, a skill-gap table and an
  editable semester tracker. The sidebar holds the student profile, coaching mode and a
  "New conversation" button.

## Run it locally

1. Install the packages:
   ```
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the project folder (it is in `.gitignore` and never committed):
   ```
   OPENAI_API_KEY=...
   ADZUNA_APP_ID=...
   ADZUNA_APP_KEY=...
   ONET_API_KEY=...
   ```
3. Build the document index (only needed again if you change the files in `rag_docs/`):
   ```
   python build_index.py
   ```
4. Start the app:
   ```
   streamlit run CareerApp.py
   ```
   The terminal shows, for each question, the retrieved chunks, every tool call with its
   arguments and result, and the final answer.

## Deploying on Streamlit Community Cloud

Add the same keys under **Settings → Secrets**, at the top level (not under a `[section]`),
so the app can read them as environment variables:
```
OPENAI_API_KEY = "..."
ADZUNA_APP_ID = "..."
ADZUNA_APP_KEY = "..."
ONET_API_KEY = "..."
```

## Project structure

```
CareerApp.py               Streamlit interface
CareerAgent.py             agent, system prompt, RAG retrieval, terminal logging
Career_Tools.py            the four tools
build_index.py             builds the FAISS index from rag_docs/
rag_docs/                  documents used for RAG
faiss_index/               saved vector index (built by build_index.py)
tool_files/skill_resources.csv   skill -> course / club / certification list
requirements.txt
```