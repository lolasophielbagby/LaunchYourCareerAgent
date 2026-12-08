import os
import json
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from CareerAgent import create_chat_history, get_agent_response
from Career_Tools import PLAN_FILE

agent_icon = "🚀"

# map each chat role to its avatar
AVATARS = {
    "user": "🎓",
    "assistant": "🚀",
}

TOOL_LABELS = {
    "search_jobs": "Searched job postings",
    "get_occupation_skills": "Looked up O*NET skills",
    "skill_gap": "Ran a skill-gap check",
    "build_semester_plan": "Built a semester plan",
}

STATUS_OPTIONS = ["Not started", "In progress", "Done"]


def read_resume(file) -> str:
    """Pull the text out of an uploaded PDF or TXT resume. Returns '' if nothing is readable."""
    try:
        if file.name.lower().endswith(".pdf"):
            reader = PdfReader(file)
            return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        return file.getvalue().decode("utf-8", errors="ignore").strip()
    except Exception as e:
        st.warning(f"Could not read {file.name}: {e}")
        return ""


st.set_page_config(page_title="Launch - Career Coach", page_icon=agent_icon)

# custom CSS (gradient title + rounded buttons)
st.markdown(
    """
    <style>
    h1 {
        background: linear-gradient(90deg, #6C5CE7, #00CEC9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    div.stButton > button {
        border-radius: 12px;
        border: 1px solid #6C5CE7;
        width: 100%;
    }
    div.stButton > button:hover {
        border-color: #00CEC9;
        color: #00CEC9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🚀 Launch")
st.caption("Career coach for college students: roles, resumes, interviews, and plans")

# session_state survives Streamlit's rerun on every click, so it holds the memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()
# which tools were used for each assistant message: {message index: [tool names]}
if "tool_log" not in st.session_state:
    st.session_state.tool_log = {}
# latest skill gap and plan, kept per user so two students never see each other's results
if "skill_gap" not in st.session_state:
    st.session_state.skill_gap = None
if "plan_df" not in st.session_state:
    st.session_state.plan_df = None

# sidebar with profile, coaching mode, and buttons
with st.sidebar:
    # resume upload: when a student uploads their own, it replaces the sample student
    st.header("📄 Your resume")
    uploaded_file = st.file_uploader("Upload your resume (PDF or TXT)", type=["pdf", "txt"])
    resume_text = ""
    if uploaded_file is not None:
        resume_text = read_resume(uploaded_file)
        if resume_text:
            st.success(f"Coaching you from {uploaded_file.name}")
        else:
            st.warning("No text found in that file (a scanned PDF has none). Try a TXT or a text-based PDF.")
    else:
        st.caption("No resume uploaded: Launch coaches the sample student.")

    st.divider()
    st.header("🎓 Your profile")
    major = st.text_input("Major", placeholder="e.g. Marketing")
    grad = st.text_input("Graduation date", placeholder="e.g. May 2028")
    target = st.text_input("Target role / industry", placeholder="e.g. Product marketing intern")
    experience = st.text_area("Clubs, jobs, projects, skills", placeholder="List what you've done")

    st.divider()
    mode = st.selectbox(
        "🎯 Coaching mode",
        [
            "General coaching",
            "Resume bullets",
            "STAR interview stories",
            "Mock interview",
            "Semester action plan",
        ],
    )

    st.divider()
    if st.button("New conversation"):
        st.session_state.chat_history = create_chat_history()
        st.session_state.tool_log = {}
        st.session_state.skill_gap = None
        st.session_state.plan_df = None
        st.rerun()

    transcript = "\n\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in st.session_state.chat_history
    )
    st.download_button(
        "💾 Save conversation",
        data=transcript or "No messages yet.",
        file_name="launch_chat.txt",
    )

# profile text sent to the agent: only the fields that were filled in, plus the mode
fields = {
    "Major": major,
    "Graduation date": grad,
    "Target role/industry": target,
    "Clubs, jobs, projects, skills": experience,
}
profile_lines = [f"{label}: {value.strip()}" for label, value in fields.items() if value.strip()]
profile_lines.append(f"Current coaching mode: {mode} (focus your answer on this mode)")
profile = "\n".join(profile_lines)

chat_tab, gap_tab, plan_tab = st.tabs(["💬 Coach", "🔍 Skill gaps", "📅 Semester tracker"])

# ---------- Coach tab: the conversation ----------
with chat_tab:
    for i, message in enumerate(st.session_state.chat_history):
        used = st.session_state.tool_log.get(i)
        if used:
            st.caption("🔧 " + " · ".join(TOOL_LABELS.get(t, t) for t in used))
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["content"])

    # quick-start buttons (only before the first message)
    if len(st.session_state.chat_history) == 0:
        st.markdown("**Try one of these to get started:**")
        c1, c2, c3 = st.columns(3)
        if c1.button("📄 Improve a resume bullet"):
            st.session_state.pending = "Help me improve a resume bullet."
        if c2.button("🎤 Mock interview"):
            st.session_state.pending = "Run a mock interview with me."
        if c3.button("🗺️ Build my plan"):
            st.session_state.pending = "Build me a semester-by-semester career action plan."

# ---------- Skill gaps tab: table of the latest skill_gap result ----------
with gap_tab:
    gap = st.session_state.skill_gap
    if not gap:
        st.info("Ask Launch to compare your skills with a role (for example: "
                "\"What are my skill gaps for a financial analyst role?\") and the result shows up here.")
    else:
        if gap.get("match_percent") is not None:
            st.metric("Match with target role", f"{gap['match_percent']}%")
            st.progress(gap["match_percent"] / 100)
        gap_rows = ([{"Skill": s, "Status": "✅ You have it"} for s in gap.get("matched_skills", [])]
                    + [{"Skill": s, "Status": "❌ Missing"} for s in gap.get("missing_skills", [])])
        st.dataframe(pd.DataFrame(gap_rows), hide_index=True, use_container_width=True)

# ---------- Semester tracker tab: editable plan with progress ----------
with plan_tab:
    plan = st.session_state.plan_df
    if plan is None:
        st.info("Ask Launch to build a semester plan and it shows up here, where you can track your progress.")
    else:
        edited = st.data_editor(
            plan,
            hide_index=True,
            use_container_width=True,
            disabled=["semester", "skill", "type", "action"],  # only status is editable
            column_config={"status": st.column_config.SelectboxColumn("status", options=STATUS_OPTIONS)},
            key="plan_editor",
        )
        st.session_state.plan_df = edited
        done = (edited["status"] == "Done").sum()
        st.progress(done / len(edited), text=f"{done} of {len(edited)} steps done")
        st.download_button(
            "📥 Download plan (CSV)",
            data=edited.to_csv(index=False),
            file_name="semester_plan.csv",
            mime="text/csv",
        )

# chat_input stays outside the tabs so it is pinned to the bottom of the page
user_prompt = st.chat_input("Ask Launch about your career...") or st.session_state.pop("pending", None)

if user_prompt:
    with chat_tab:
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(user_prompt)
        try:
            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                with st.spinner("Launch is thinking..."):
                    answer, tool_results = get_agent_response(
                        st.session_state.chat_history, user_prompt, profile, resume_text)
        except Exception as e:
            # the history is only updated after a successful call, so nothing to roll back
            st.error(f"Something went wrong talking to the agent: {e}")
        else:
            tools = [name for name, _ in tool_results]
            if tools:
                st.session_state.tool_log[len(st.session_state.chat_history) - 1] = tools

            # keep the structured tool output so the tabs can show it as tables
            for name, output in tool_results:
                if name == "skill_gap":
                    try:
                        st.session_state.skill_gap = json.loads(output)
                    except json.JSONDecodeError:
                        pass  # the tool returned a message (e.g. "ask for skills"), not data
                # a real plan is a table starting with the "semester" header; anything else is a message
                elif (name == "build_semester_plan" and output.lstrip().startswith("semester")
                      and os.path.exists(PLAN_FILE)):
                    st.session_state.plan_df = pd.read_csv(PLAN_FILE)

            # redraw from the updated history so captions, tabs and buttons reflect the new state
            st.rerun()
