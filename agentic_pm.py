import streamlit as st
from langchain_core.runnables import Runnable
from langgraph.graph import END, StateGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# 1. Setup Gemini API Key
try:
    gemini_api_key = st.secrets["GEMINI_API_KEY"]
except KeyError:
    st.error("GEMINI_API_KEY not found in Streamlit secrets.")
    gemini_api_key = None

if not gemini_api_key:
    st.stop()

# 2. Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=gemini_api_key,
)


def response_text(response) -> str:
    """Return readable text from either string or block-based model content."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if text:
                    text_parts.append(str(text))
        if text_parts:
            return "\n".join(text_parts)
    return str(content)


# 3. Agent Helper
def simple_agent(name: str, prompt_template: str) -> Runnable:
    def _agent(state: dict) -> dict:
        input_text = state.get("input", "")
        history = state.get("history", "")
        csv_content = state.get("csv_content", "")[:30000]
        filename = state.get("filename", "uploaded_data.csv")

        resolved_template = prompt_template.replace("{filename}", filename)
        full_prompt = (
            f"{resolved_template}\n\nCSV data (semicolon-delimited):\n{csv_content}\n\n"
            f"User's original request: {input_text}\n\n{history}"
        )
        if state.get("user_input"):
            full_prompt += f"\n\nUser's follow-up question: {state['user_input']}"

        response = llm.invoke([HumanMessage(content=full_prompt)])
        content = response_text(response).strip()

        return {
            **state,
            "input": input_text,
            "history": history + f"\n\n[{name}]\n{content}",
            "output": content,
        }

    return _agent


# 4. Chief Agent
def chief_agent(state: dict) -> dict:
    input_text = state.get("input", "")
    user_input = state.get("user_input", "")
    csv_content = state.get("csv_content", "")[:1000]

    decision_prompt = f"""
Choose the best single agent for the user's request. Return only one exact name:

- summarizer: explain the data or answer a general question about it
- insight_generator: explore trends, patterns, anomalies, or driving behavior
- question_generator: suggest useful follow-up questions
- visualization_agent: the user specifically asks for a chart, graph, or visual

User request: {input_text}
Follow-up question: {user_input}
CSV sample: {csv_content}
"""

    response = llm.invoke([HumanMessage(content=decision_prompt)])
    content = response_text(response).strip().lower()

    valid_agents = {
        "summarizer",
        "insight_generator",
        "question_generator",
        "visualization_agent",
    }
    # Allow harmless surrounding whitespace/punctuation, but do not expose
    # unexpected model output as a graph route.
    next_agent = next(
        (agent for agent in valid_agents if content.strip(' \t\n\r.,\"\'`') == agent),
        "summarizer",
    )

    return {
        **state,
        "next_agent": next_agent,
    }


# 5. Define Agents
summarizer = simple_agent(
    "Vehicle Data Analyst",
    """You are a friendly vehicle data analyst speaking directly to the vehicle owner.
Answer the user's question first in natural, conversational language. Avoid robotic labels such as 'Key Metrics' and do not repeat the question as a heading.

Use the CSV as the source of truth. Include a short 'What the data shows' section with 2–4 useful statistics (with units and the date/range when available), followed by a plain-language interpretation relevant to the question. For driving behavior, consider driving mode, speed, distance, idle time, and other relevant fields that actually exist in the file. Explain what the numbers suggest without judging the driver.

Never invent values, units, context, or trends. Distinguish observation from interpretation, and do not claim one metric caused another based on correlation alone. If a requested metric is absent, say so plainly and continue with the available data. Keep the answer concise and easy to scan.

When a small visual would make a trend clearer, add a compact text bar chart using values copied from the data; otherwise do not add one. Do not output Python, JSON, chart specifications, or model/tool metadata. Finish with: _Data extracted from {filename}_""",
)

insight_generator = simple_agent(
    "Vehicle Data Analyst",
    """Answer the user's question in a friendly, conversational way. Analyze only the supplied CSV, and lead with the direct answer. Then give a concise set of relevant statistics with units and dates, explain the most useful patterns in plain language, and distinguish observed patterns from possible interpretations. Do not infer causation, invent facts, or include irrelevant metrics. If a field needed to answer is missing, mention that and use the available evidence. Add a compact text bar chart only when it genuinely helps explain a trend, using values from the data. Do not output code, JSON, chart specifications, or metadata. Finish with: _Data extracted from {filename}_""",
)

question_generator = simple_agent(
    "Question Generator Agent",
    """Suggest 3–5 useful follow-up questions in a warm, conversational tone. Tailor them to patterns and fields present in the supplied vehicle data; do not suggest questions about fields that are absent. Keep them concise and add the footer: _Data extracted from {filename}_""",
)

visualization_agent = simple_agent(
    "Visualization Agent",
    """Respond conversationally and provide a compact visual representation of the requested data when the CSV supports it. Use a simple text bar chart with clearly labeled categories/dates and values, then briefly explain what it shows. Choose only fields actually present in the CSV, preserve units, and do not invent or extrapolate values. If a rendered chart cannot be produced from this text-only response, be transparent and provide the text chart rather than claiming an image was generated. Do not output Python or JSON. Finish with: _Data extracted from {filename}_""",
)

# 6. Build LangGraph
graph_builder = StateGraph(dict)
graph_builder.set_entry_point("Chief Agent")

graph_builder.add_node("Chief Agent", chief_agent)
graph_builder.add_node("Summarizer", summarizer)
graph_builder.add_node("Insight Generator", insight_generator)
graph_builder.add_node("Question Generator", question_generator)
graph_builder.add_node("Visualization Agent", visualization_agent)

graph_builder.add_conditional_edges(
    "Chief Agent",
    lambda state: state["next_agent"],
    {
        "summarizer": "Summarizer",
        "insight_generator": "Insight Generator",
        "question_generator": "Question Generator",
        "visualization_agent": "Visualization Agent",
    },
)

graph_builder.add_edge("Summarizer", END)
graph_builder.add_edge("Insight Generator", END)
graph_builder.add_edge("Question Generator", END)
graph_builder.add_edge("Visualization Agent", END)

pm_graph = graph_builder.compile()


# 7. Run the Graph
def run_pm_agent(
    problem_statement: str,
    filename: str = "uploaded_data.csv",
    csv_content: str = "",
    follow_up: str = None,
):
    print("\nRunning Vehicle Data Analyst for:", problem_statement)
    state = {
        "input": problem_statement,
        "filename": filename,
        "csv_content": csv_content,
        "history": "",
    }
    if follow_up:
        state["user_input"] = follow_up

    final_state = pm_graph.invoke(state)
    question_display = follow_up if follow_up else problem_statement
    agent_response = final_state.get("output", "No agent response was generated.")
    final_state["output"] = (
        f"**Your Question:** {question_display}\n\n{agent_response}"
    )

    print("\nFinal Output:\n")
    print(final_state["output"])
    return final_state
