import streamlit as st

from pipeline import run_research_pipeline


st.set_page_config(
    page_title="Multi-Agent Research Studio",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a, #1d4ed8);
        border-radius: 18px;
        padding: 1.2rem 1.4rem;
        color: white;
        margin-bottom: 1rem;
    }
    .agent-card {
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.9rem;
        background: #ffffff;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .tiny-muted {
        color: #64748b;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_report(report_text: str) -> None:
    if not report_text:
        st.info("No report content was generated.")
        return

    lines = [line.strip() for line in report_text.splitlines() if line.strip()]
    sections = []
    current_title = None
    current_items = []

    for line in lines:
        lowered = line.lower()
        if lowered.startswith("introduction") or lowered.startswith("key findings") or lowered.startswith("conclusion") or lowered.startswith("sources"):
            if current_title is not None:
                sections.append((current_title, current_items))
            current_title = line
            current_items = []
        else:
            current_items.append(line)

    if current_title is not None:
        sections.append((current_title, current_items))

    if not sections:
        st.markdown(report_text)
        return

    for title, items in sections:
        st.subheader(title)
        if not items:
            st.write("No details provided.")
            continue

        for item in items:
            if item.startswith("- "):
                st.markdown(f"- {item[2:]}")
            else:
                st.write(item)
        st.write("")


st.title("🧠 Multi-Agent Research Studio")
st.caption("Turn a topic into a clear, structured research report with a visible workflow for every agent.")

with st.sidebar:
    st.header("Research Setup")
    topic = st.text_input(
        "Enter a topic",
        placeholder="e.g. AI in healthcare",
        help="Use a specific and recent topic for better results.",
    )

    run_button = st.button("Generate report", use_container_width=True, type="primary")

    st.divider()
    st.markdown("### How the agents work")
    st.markdown("- Search Agent: finds relevant web sources")
    st.markdown("- Reader Agent: selects and scrapes the best source")
    st.markdown("- Writer Chain: builds the report")
    st.markdown("- Critic Chain: reviews the quality of the report")

    st.divider()
    st.markdown("### Tips")
    st.markdown("- Be specific for better results.")
    st.markdown("- Make sure your API keys are available in the environment.")

if not topic.strip():
    st.info("Type a research topic in the sidebar and click Generate report to start.")

    st.markdown(
        "<div class='hero-card'>"
        "<h3>What this app does</h3>"
        "<p>It runs a simple multi-agent research flow: search, read, write, and review.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("<div class='agent-card'><b>Search Agent</b><br><span class='tiny-muted'>Finds the most relevant sources.</span></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='agent-card'><b>Reader Agent</b><br><span class='tiny-muted'>Reads and extracts the best content.</span></div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='agent-card'><b>Writer Chain</b><br><span class='tiny-muted'>Builds a structured report.</span></div>", unsafe_allow_html=True)
    with col4:
        st.markdown("<div class='agent-card'><b>Critic Chain</b><br><span class='tiny-muted'>Reviews the report for quality.</span></div>", unsafe_allow_html=True)

    st.stop()

if run_button:
    try:
        with st.spinner("Gathering information and writing your report..."):
            result = run_research_pipeline(topic)

        st.success("Research complete")

        st.markdown(
            "<div class='hero-card'>"
            f"<h3>Research flow completed for: {topic}</h3>"
            "<p>Every agent has contributed to the final result.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("<div class='agent-card'><b>Search Agent</b><br><span class='tiny-muted'>Completed source discovery.</span></div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='agent-card'><b>Reader Agent</b><br><span class='tiny-muted'>Completed content extraction.</span></div>", unsafe_allow_html=True)
        with col3:
            st.markdown("<div class='agent-card'><b>Writer Chain</b><br><span class='tiny-muted'>Completed report drafting.</span></div>", unsafe_allow_html=True)
        with col4:
            st.markdown("<div class='agent-card'><b>Critic Chain</b><br><span class='tiny-muted'>Completed feedback review.</span></div>", unsafe_allow_html=True)

        summary_tab, report_tab, feedback_tab = st.tabs(["Summary", "Report", "Feedback"])

        with summary_tab:
            st.subheader("Research Snapshot")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Topic", topic)
            with col_b:
                st.metric("Search Results", "Collected" if result.get("search_results") else "Pending")
            with col_c:
                st.metric("Scraped Content", "Collected" if result.get("scraped_content") else "Pending")

            with st.expander("Search Highlights", expanded=True):
                st.text(result.get("search_results", "")[:3000])

            with st.expander("Scraped Content Preview", expanded=False):
                st.text(result.get("scraped_content", "")[:3000])

        with report_tab:
            st.subheader("Generated Report")
            render_report(result.get("report", "No report generated."))

        with feedback_tab:
            st.subheader("Critic Feedback")
            st.markdown(result.get("feedback", "No feedback generated."))

    except Exception as exc:
        st.error(f"Something went wrong while generating the report: {exc}")
