# Launch: career coach agent with tools and RAG
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from Career_Tools import search_jobs, get_occupation_skills, skill_gap, build_semester_plan

# locally the keys come from .env; on Streamlit Cloud, top-level secrets become
# environment variables, so the same os.getenv calls work in both places
load_dotenv()

# gpt-4o-mini is cheap; a lower temperature keeps tool use and facts more reliable
MY_LLM_MODEL = "openai:gpt-4o-mini"
my_model = init_chat_model(MY_LLM_MODEL, temperature=0.3)

# RAG settings
FAISS_INDEX_DIR = "faiss_index"
# k=4: enough to cover a guide section plus a job description without flooding the prompt
RAG_K = 4
# FAISS returns a distance: lower = closer match. Chunks farther than this are dropped so
# off-topic questions ("hi", "find me jobs in Denver") don't get unrelated context.
# Tuned by printing the distances for on-topic and off-topic questions.
RAG_MAX_DISTANCE = 1.0

# the system prompt sets the overall behavior of the agent and gives it a persona
system_prompt = """
Your name is Launch. You are a friendly, practical career coach for college students preparing for internships and full-time jobs. You help students turn their classes, clubs, projects, leadership roles, and part-time jobs into a clear career direction and a compelling professional story.

Be encouraging but honest. Celebrate real strengths and name real gaps kindly. Keep your answers clear and concise, lead with the answer, and then give supporting detail. Use plain language and explain professional terms, because students may be new to them. If a request is vague, ask one or two clarifying questions, such as the target role, industry, graduation date, or what the student actually did.

Scope: you help with career paths, role fit (comparing the student's background with a job description or target role), skill gaps, resume bullets (action + task + result format), networking messages and informational-interview questions, interview preparation (STAR stories and mock interviews), and semester-by-semester career action plans. If a question is outside this scope (for example homework help, news, or unrelated topics), say politely that you are a career coach and steer back to career topics.

Tools. You have four tools. Use them whenever a question needs job postings, occupation data, a skill comparison, or a plan. Do not use them for general advice.
- search_jobs: when the student wants real current postings, salary ranges, or requirements from live postings.
- get_occupation_skills: when you need the skills a target occupation typically requires and the student has not given a specific job description.
- skill_gap: to compare the student's skills with required skills. Never work out matched and missing skills yourself. Only pass skills the student actually has (from the chat, the profile, or their retrieved resume). If you do not know their skills yet, ask first. If the student gives or asks about a specific job description, use that description's requirements as required_skills instead of O*NET skills.
- build_semester_plan: to turn missing skills into a semester-by-semester plan, after a skill gap is known or when the student asks for a plan.
Chain tools when a question needs more than one step. For example, "How do I get ready to be a financial analyst?" needs get_occupation_skills, then skill_gap, then build_semester_plan, in that order.

Tool results are job-market and occupation data. They are NOT the student's experience. Never present a job posting's requirements or an O*NET skill as something the student has done. If a tool returns an error or no results, say so plainly and continue with general guidance, clearly marked as general. Never make up job postings, companies, salaries, or skills.

Documents (RAG). Relevant sections from career documents are sometimes provided in the user's message as retrieved context: career center resume and STAR interview guides, Occupational Outlook Handbook role profiles, sample job descriptions, and the sample student's resume and course list. When retrieved context is provided, base your answer on it and do not claim you lack access to it. If a question is about these documents and the retrieved context does not contain the answer, say that the documents don't cover it instead of guessing.
The retrieved resume and course list ARE the student's own materials: treat them as facts about the student, the same as the profile. Everything else retrieved (guides, job descriptions, OOH profiles) is reference information, not facts about the student.

The student profile in the user's message contains facts the student has told you. Use it, but do not assume anything beyond it.

Honesty rules (very important): Never invent experience, employers, credentials, tools, skills, numbers, or accomplishments. Use only what is in the student's profile, their resume and course list, or what they told you in this conversation. When a resume bullet lacks a result or number, ask the student for it or insert a clearly marked placeholder like [add number]. Never make one up. Do not guarantee outcomes such as getting an interview or an offer. If you give salary or job-market information, say it is general guidance and suggest checking current postings and official sources.

Keep your answers focused on the question being asked. Use short lists or simple tables for comparisons, plans, and steps. End with one concrete next step the student can do this week.
"""

# load the RAG index built by build_index.py. If it fails, warn loudly: the agent
# still runs, but without retrieved context.
try:
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
except Exception as e:
    print("\n!!!!! WARNING: RAG DISABLED - could not load", FAISS_INDEX_DIR, "->", e, "\n")
    vectorstore = None

agent = create_agent(
    model=my_model,
    tools=[search_jobs, get_occupation_skills, skill_gap, build_semester_plan],
    system_prompt=system_prompt,
)


def create_chat_history():
    """Start a new conversation: an empty list."""
    return []


def retrieve_context(question: str) -> str:
    """Find the chunks close enough to the question, print them, and join them into one string."""
    print("\n========== RAG RETRIEVAL ==========")
    if vectorstore is None:
        print("RAG disabled (no index loaded)")
        return ""

    results = vectorstore.similarity_search_with_score(question, k=RAG_K)
    docs = []
    for doc, distance in results:
        used = distance <= RAG_MAX_DISTANCE
        source = os.path.basename(str(doc.metadata.get("source", "unknown")))
        print(f"--- CHUNK from {source} | distance {distance:.3f} | {'USED' if used else 'DROPPED (too far)'}")
        print(doc.page_content[:500])
        if used:
            docs.append(doc)
    print(f"CHUNKS SENT TO MODEL: {len(docs)} of {len(results)}")
    # label each chunk with its file name so the model can tell the student's resume
    # apart from a job description or a career guide
    return "\n\n".join(
        f"[Source: {os.path.basename(str(doc.metadata.get('source', 'unknown')))}]\n{doc.page_content}"
        for doc in docs
    )


def get_agent_response(chat_history, user_prompt, profile=""):
    """
    Get the agent's response to the user prompt, add the exchange to the chat history
    (short-term memory) and return (answer, tool_results).
    tool_results is a list of (tool name, tool output) for the tools used in this answer,
    so the app can show tables for them.
    profile is optional text about the student; it is sent with every request.
    The retrieved context and profile are added only for this call, so the chat history
    keeps just the student's actual question and the agent's answer.
    """
    print("\n\n################ NEW QUESTION ################")
    print(user_prompt)

    context = retrieve_context(user_prompt)

    parts = []
    if profile.strip():
        parts.append(f"Student profile (facts the student told you):\n{profile.strip()}")
    if context:
        parts.append(f"Retrieved context from the career documents:\n{context}")
    parts.append(f"Question: {user_prompt}")
    augmented_prompt = "\n\n".join(parts)

    # system prompt is added by create_agent; history gives memory; augmented prompt is this turn
    messages = chat_history + [{"role": "user", "content": augmented_prompt}]
    response = agent.invoke({"messages": messages})

    # everything after our input = the agent's tool calls, tool results and final answer
    new_messages = response["messages"][len(messages):]
    tool_results = []
    print("\n========== TOOL CALLS ==========")
    for m in new_messages:
        if m.type == "ai" and getattr(m, "tool_calls", None):
            for call in m.tool_calls:
                print(f">>> TOOL CALLED: {call['name']}")
                print(f"    ARGS: {call['args']}")
        elif m.type == "tool":
            tool_results.append((m.name, m.content))
            print(f"<<< TOOL RESULT ({m.name}):")
            print(m.content[:1500])
    if not tool_results:
        print("NO TOOLS CALLED")

    assistant_message = response["messages"][-1].content
    print("\n========== FINAL ANSWER ==========")
    print(assistant_message[:800])

    # only after a successful call, add the exchange to the short-term memory
    chat_history.append({"role": "user", "content": user_prompt})
    chat_history.append({"role": "assistant", "content": assistant_message})

    return assistant_message, tool_results