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
    """Normalize LangChain response content to a string."""
    content = response.content
    return content if isinstance(content, str) else str(content)


# 3. Agent Helper
def simple_agent(name: str, prompt_template: str) -> Runnable:
    def _agent(state: dict) -> dict:
        input_text = state.get("input", "")
        history = state.get("history", "")
        csv_content = state.get("csv_content", "")[:30000]
        filename = state.get("filename", "uploaded_data.csv")

        resolved_template = prompt_template.replace("{filename}", filename)
        full_prompt = (
            f"{resolved_template}\n\nCSV Content:\n{csv_content}\n\n"
            f"Problem Statement: {input_text}\n\n{history}"
        )
        if state.get("user_input"):
            full_prompt += f"\n\nFollow-up Question: {state['user_input']}"

        response = llm.invoke([HumanMessage(content=full_prompt)])
        content = response_text(response)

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
    csv_content = state.get("csv_content", "")[:1000]

    decision_prompt = f"""
You are the Chief Agent. Based on the user's request and the CSV content, decide which ONE of the following agents should be invoked:

- "summarizer"
- "insight_generator"
- "question_generator"
- "visualization_agent"

Only return exactly one agent name. Do not explain.

User input: {input_text}
CSV content (truncated): {csv_content}
"""

    response = llm.invoke([HumanMessage(content=decision_prompt)])
    content = response_text(response).strip().lower()

    valid_agents = {
        "summarizer",
        "insight_generator",
        "question_generator",
        "visualization_agent",
    }
    next_agent = content if content in valid_agents else "summarizer"

    return {
        **state,
        "next_agent": next_agent,
    }


# 5. Define Agents
summarizer = simple_agent(
    "Summarizer Agent",
    """You are a summarization agent. Do not generate code or visualizations.

Summarize the cleaned vehicle data using the following format:

📊 **Key Metrics**
Choose the 5 most relevant metrics from the dataset. Present them as short bullet points with units — no full sentences. Example:
- Metric Name: Value or Range

💡 **Insights**
Write 3 full-sentence bullet points highlighting trends, anomalies, or patterns. Use plain language and avoid technical jargon.

Do not ask the user to choose metrics. Select what’s most meaningful based on the data. Only include metrics and insights that show variation or behavior worth noting.

Add footer: 'Data extracted from {filename}'""",
)

insight_generator = simple_agent(
    "Insight Generator Agent",
    "Analyze the summary and generate interesting insights, patterns, or anomalies. Add footer: 'Data extracted from {filename}'",
)

question_generator = simple_agent(
    "Question Generator Agent",
    """Based on the insights, suggest 3–5 follow-up questions in a conversational tone, e.g.:
- 'Would you like to check the trend of oil temperature over the last 7 days?'
- 'Should we explore how fuel efficiency varied across different driving speeds?'
Add footer: 'Data extracted from {filename}'""",
)

visualization_agent = simple_agent(
    "Visualization Agent",
    "Generate a visualization specification for key metrics like distance, fuel efficiency, battery SOH, and speed. Include chart type, fields, title, and any units. Do not claim that an image was generated. Add footer: 'Data extracted from {filename}'",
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
        f"**Your Question:** {question_display}\n\n"
        f"**Agent Response:**\n{agent_response}"
    )

    print("\nFinal Output:\n")
    print(final_state["output"])
    return final_state
