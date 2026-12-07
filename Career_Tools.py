import os
import json
import requests
import pandas as pd
from dotenv import load_dotenv
from langchain.tools import tool

load_dotenv()

# relative paths so the app runs the same locally and on Streamlit Cloud
RESOURCES_FILE = "tool_files/skill_resources.csv"   # skill -> course / club / certification
PLAN_FILE = "tool_files/semester_plan.csv"          # latest plan, read by the app's tracker tab


def _norm(s) -> str:
    return str(s).strip().lower()


def _skills_match(a: str, b: str) -> bool:
    # substring match in either direction so "excel" matches "microsoft excel",
    # but very short phrases must match exactly, otherwise "r" or "c" would
    # match every skill that contains that letter
    if len(a) < 3 or len(b) < 3:
        return a == b
    return a in b or b in a


@tool
def search_jobs(query: str, location: str = "", limit: int = 5) -> str:
    """
    Use this tool when the student wants real, current job or internship postings for a
    role, or wants to see salary ranges or requirements from live postings. Searches Adzuna.
    Do NOT use it for general career advice, for the skills a role needs in general
    (use get_occupation_skills), or for the sample job descriptions in the documents
    (those come from the retrieved context).
    query is a job title or keywords (for example 'financial analyst intern').
    location is an optional US city or state. limit is how many postings to return (1-10).
    Job postings are market data. They are NOT the student's experience.
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return "Job search is not set up: ADZUNA_APP_ID / ADZUNA_APP_KEY are missing."
    if not query or not query.strip():
        return "No job title was given. Ask the student which role to search for."

    try:
        limit = max(1, min(int(limit), 10))
    except (TypeError, ValueError):
        limit = 5

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "results_per_page": limit,
        "content-type": "application/json",
    }
    if location:
        params["where"] = location

    url = "https://api.adzuna.com/v1/api/jobs/us/search/1"
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        results = r.json().get("results", [])

        # nothing found: retry matching ANY of the words instead of all of them
        if not results:
            loose = {k: v for k, v in params.items() if k != "what"}
            loose["what_or"] = query
            r = requests.get(url, params=loose, timeout=15)
            r.raise_for_status()
            results = r.json().get("results", [])
    except Exception as e:
        return f"Job search error: {str(e)}"

    jobs = []
    for j in results:
        jobs.append({
            "title": j.get("title"),
            "company": (j.get("company") or {}).get("display_name"),
            "location": (j.get("location") or {}).get("display_name"),
            # many postings have no salary; say so instead of leaving a blank the LLM might fill in
            "salary_min": j.get("salary_min") or "not listed",
            "salary_max": j.get("salary_max") or "not listed",
            "url": j.get("redirect_url"),
            "description_snippet": (j.get("description") or "")[:400],
        })
    if not jobs:
        return f"No postings found for '{query}'."
    return json.dumps(jobs)


# O*NET Web Services version 2: every request sends the API key in an X-API-Key header
ONET_BASE_URL = "https://api-v2.onetcenter.org"
# O*NET returns long lists one page at a time; 5 pages is far more than any occupation needs,
# and the cap stops a bad "next" link from looping forever
ONET_MAX_PAGES = 5


def _onet_get(path_or_url: str, params: dict | None = None) -> dict:
    """
    Send one GET request to O*NET and return the JSON.
    path_or_url is a path like '/online/search', or a full 'next page' URL from O*NET.
    Raises RuntimeError with a readable message; get_occupation_skills turns it into
    text for the LLM instead of crashing the app.
    """
    api_key = os.getenv("ONET_API_KEY")
    if not api_key:
        raise RuntimeError("O*NET is not set up: ONET_API_KEY is missing.")

    url = path_or_url if path_or_url.startswith("http") else ONET_BASE_URL + path_or_url
    r = requests.get(url, params=params,
                     headers={"X-API-Key": api_key, "Accept": "application/json"}, timeout=15)
    if r.status_code == 401:
        raise RuntimeError("O*NET rejected the API key (401). Check ONET_API_KEY.")
    if r.status_code == 404:
        raise RuntimeError(f"O*NET has no data for this request (404): {url}")
    r.raise_for_status()
    return r.json()


def _onet_get_all(path: str, list_field: str) -> list:
    """Collect every item of a paginated O*NET list (for example all 35 skills) by following 'next'."""
    data = _onet_get(path)
    items = list(data.get(list_field, []))
    pages = 1
    while data.get("next") and pages < ONET_MAX_PAGES:
        data = _onet_get(data["next"])
        items.extend(data.get(list_field, []))
        pages += 1
    return items


@tool
def get_occupation_skills(occupation: str) -> str:
    """
    Use this tool when you need the skills a target occupation typically requires, for
    example to find out what a financial analyst needs before running skill_gap.
    It looks the occupation up in O*NET and returns two lists:
    - skills: general skills ranked by importance (0-100), such as Critical Thinking
    - technology_skills: software and tools used in the job, such as Microsoft Excel or SQL
    For skill_gap, pass both lists together as required_skills.
    Do NOT use it to find job postings (use search_jobs), to learn the student's own
    skills (ask the student or use their profile/resume), or when the student has given
    a specific job description (use that description's requirements instead).
    occupation is a job title such as 'financial analyst'.
    O*NET skills are occupation data. They are NOT the student's skills.
    """
    if not occupation or not occupation.strip():
        return "No occupation was given. Ask the student which role they are targeting."
    try:
        # end=1: only the best match; O*NET ranks search results by relevance
        found = _onet_get("/online/search", {"keyword": occupation, "start": 1, "end": 1})
        matches = found.get("occupation", [])
        if not matches:
            return f"No O*NET occupation found for '{occupation}'. Try a more common job title."
        code, title = matches[0]["code"], matches[0]["title"]

        skill_items = _onet_get_all(f"/online/occupations/{code}/details/skills", "element")
        tech_categories = _onet_get_all(f"/online/occupations/{code}/details/technology_skills", "category")
    except Exception as e:
        return f"O*NET error: {str(e)}"

    # general skills: v2 gives an "importance" score (0-100) for each skill
    skills = [{"skill": el.get("name"), "importance": el.get("importance") or 0}
              for el in skill_items if el.get("name")]
    skills.sort(key=lambda s: s["importance"], reverse=True)

    # technology skills: each category (e.g. "Spreadsheet software") lists example products;
    # hot / in-demand technologies go first because employers ask for them most
    tech = []
    for cat in tech_categories:
        for ex in cat.get("example", []) + cat.get("example_more", []):
            if ex.get("title"):
                tech.append((ex["title"], bool(ex.get("hot_technology") or ex.get("in_demand"))))
    tech.sort(key=lambda t: t[1], reverse=True)
    tech_titles = list(dict.fromkeys(t[0] for t in tech))  # remove duplicates, keep order

    # top 12 of each keeps the most important items without flooding the model's context
    return json.dumps({
        "onet_title": title,
        "onet_code": code,
        "skills": skills[:12],
        "technology_skills": tech_titles[:12],
    })


@tool
def skill_gap(student_skills: list[str], required_skills: list[str]) -> str:
    """
    Use this tool to compare the student's skills with the skills a role requires.
    ALWAYS use this tool for a skill gap. NEVER work out matched and missing skills yourself.
    Only put skills in student_skills that the student has actually told you about, in this
    conversation, in their profile, or in their retrieved resume. If you do not know their
    skills yet, ask first instead of calling this tool.
    required_skills comes from get_occupation_skills, a job posting, or a job description.
    Do NOT use it for general questions about a role that don't compare the student to it.
    Returns matched skills, missing skills, and a match percentage.
    """
    have = [_norm(s) for s in student_skills if str(s).strip()]
    need = [s for s in required_skills if str(s).strip()]
    if not have:
        return "No student skills were given. Ask the student what skills they have first."
    if not need:
        return "No required skills were given. Get them from get_occupation_skills or a job description first."

    matched, missing = [], []
    for req in need:
        if any(_skills_match(_norm(req), h) for h in have):
            matched.append(req)
        else:
            missing.append(req)

    return json.dumps({
        "matched_skills": matched,
        "missing_skills": missing,
        "match_percent": round(100 * len(matched) / len(need)),
    })


@tool
def build_semester_plan(missing_skills: list[str], semesters: int = 4,
                        start_semester: str = "Next semester") -> str:
    """
    Use this tool when the student asks for a semester-by-semester action plan, usually
    after skill_gap has found missing skills. It looks each missing skill up in a list of
    courses, clubs, projects and certifications, spreads them across semesters, saves the
    plan as a CSV and returns it as a table.
    Do NOT use it before you know the missing skills, or for a single question like
    "what class teaches SQL?" with no plan requested.
    missing_skills usually comes from skill_gap.
    semesters is how many semesters to plan across (1-8, default 4).
    start_semester is a label for the first semester, such as 'Spring 2027'.
    """
    skills = [s for s in missing_skills if str(s).strip()]
    if not skills:
        return "No missing skills were provided, so there is nothing to plan. Run skill_gap first."

    try:
        semesters = max(1, min(int(semesters), 8))
    except (TypeError, ValueError):
        semesters = 4

    try:
        resources = pd.read_csv(RESOURCES_FILE)
    except Exception as e:
        return f"Could not read the resource list ({RESOURCES_FILE}): {e}"

    rows, not_found = [], []
    slot = 0  # counts only skills that have resources, so semesters fill evenly
    for skill in skills:
        s = _norm(skill)
        hits = resources[resources["skill"].apply(lambda r: _skills_match(_norm(r), s))]
        if hits.empty:
            not_found.append(skill)
            continue
        sem = slot % semesters + 1
        slot += 1
        for _, res in hits.iterrows():
            rows.append({
                "semester": f"Semester {sem}" + (f" ({start_semester})" if sem == 1 else ""),
                "skill": skill,
                "type": res["type"],
                "action": res["resource"],
                "status": "Not started",
            })

    if not rows:
        return ("None of these skills are in the resource list: " + ", ".join(not_found)
                + ". Tell the student and give general suggestions, clearly marked as general.")

    df = pd.DataFrame(rows).sort_values("semester", kind="stable")
    os.makedirs(os.path.dirname(PLAN_FILE), exist_ok=True)
    df.to_csv(PLAN_FILE, index=False)

    result = df.to_string(index=False)
    if not_found:
        result += "\n\nNo resources on file for: " + ", ".join(not_found)
    return result