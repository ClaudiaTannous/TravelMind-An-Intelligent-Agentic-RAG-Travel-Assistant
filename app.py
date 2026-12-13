"""TravelMind browser interface. Run with python -m streamlit run app.py."""
import json
from uuid import uuid4

import streamlit as st

st.set_page_config(page_title="TravelMind · Trip planner", page_icon="🧭", layout="centered")

from src.agent import build_agent, run_agent

LABELS = {
    "weather_tool": "Weather · Open-Meteo",
    "currency_tool": "Currency · Frankfurter",
    "search_attractions": "Attractions · FAISS",
}
EXAMPLES = {
    "Plan a day in Barcelona": (
        "I have 2,000 ILS for Barcelona tomorrow. Convert my budget to euros, "
        "check the forecast and recommend three places that suit the weather. "
        "Cite each place and tell me which costs you can verify."
    ),
    "Explore art in Paris": "Where in Paris can I see Monet’s Water Lilies?",
    "Check London weather": "What is the forecast for London tomorrow?",
    "Convert a budget": "How much is 1,500 ILS in euros?",
}


def reset():
    # Keep each visitor's agent and conversation private to this browser session.
    st.session_state.thread = uuid4().hex
    st.session_state.turns = []
    st.session_state.pop("agent", None)


def display_value(value, unit=""):
    return "Unavailable" if value is None else f"{value}{unit}"


def render_tool(entry):
    name = entry["name"]
    raw = entry["content"]
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        st.caption("No structured result available.")
        return
    if isinstance(data, dict) and "error" in data:
        st.warning(str(data["error"]))
        return
    if name == "search_attractions" and isinstance(data, list):
        st.caption("Retrieved candidates in similarity order. Scores are cosine similarities.")
        for rank, item in enumerate(data, 1):
            if not isinstance(item, dict):
                continue
            score = item.get("score")
            suffix = f" · {score:.3f}" if isinstance(score, (int, float)) else ""
            st.markdown(f"**{rank}. {item.get('name', 'Place')}**{suffix}")
            st.write(item.get("description", ""))
            source = item.get("source", "")
            if isinstance(source, str) and source.startswith("https://"):
                st.markdown(f"[View source ↗]({source})")
        return
    if not isinstance(data, dict):
        st.caption("No structured result available.")
        return
    if name == "weather_tool":
        st.write(f"{data.get('city', '')} · {data.get('date', '')}")
        low, high, rain = st.columns(3)
        low.metric("Low", display_value(data.get("min_temperature_c"), " °C"))
        high.metric("High", display_value(data.get("max_temperature_c"), " °C"))
        rain.metric("Precipitation", display_value(data.get("precipitation_probability_percent"), "%"))
        st.caption("Maximum wind speed · " + display_value(data.get("wind_speed_kmh"), " km/h"))
    elif name == "currency_tool":
        st.markdown(
            f"**{data.get('original_amount')} {data.get('from_currency')} → "
            f"{data.get('converted_amount')} {data.get('to_currency')}**"
        )
        st.caption(f"Reference rate · {data.get('exchange_rate')} · {data.get('date', 'Same currency')}")
    link = data.get("source_url")
    if isinstance(link, str) and link.startswith("https://"):
        st.markdown(f"[View API response ↗]({link})")


def render_answer(result):
    answer = result["answer"]
    if isinstance(answer, list):
        answer = "\n".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in answer if isinstance(block, (str, dict))
        )
    st.markdown(answer or "No answer received. Try a more specific question.")
    tools = result["tool_results"]
    st.caption(f"{result['response_time_seconds']:.2f} s · {len(tools)} tool calls this turn")
    if tools:
        with st.expander("Tools, sources and similarity scores"):
            for i, entry in enumerate(tools, 1):
                if i > 1:
                    st.divider()
                st.markdown(f"**{i} · {LABELS.get(entry['name'], entry['name'])}**")
                render_tool(entry)


if "thread" not in st.session_state:
    reset()

with st.sidebar:
    st.header("🧭 TravelMind")
    st.button("＋ New conversation", on_click=reset, use_container_width=True)
    st.divider()
    st.subheader("Try a question")
    selected = None
    for label, example in EXAMPLES.items():
        if st.button(label, use_container_width=True):
            selected = example
    st.divider()
    st.caption("Attractions and forecasts")
    st.write("Amsterdam · Barcelona · London · Paris · Rome")
    st.caption("Attraction data adapted from Wikivoyage contributors · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)")
    st.caption("Prices and opening hours are unverified. Exchange rates are indicative.")

st.caption("TRAVELMIND   /   TRIP PLANNER")
if not st.session_state.turns:
    st.title("Where are you heading?")
    st.write("Tell me your destination, dates and budget. I can look up places, check the forecast and convert currencies.")
    st.info("Try the Barcelona example in the sidebar to see all three tools in one trip plan.")
else:
    st.subheader("Your trip")
for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar="🧭"):
        render_answer(turn["result"])

typed = st.chat_input("Ask about your trip…")
question = (typed or selected or "").strip()
if question == "/new":
    reset()
    st.rerun()
elif question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant", avatar="🧭"):
        try:
            with st.spinner("Planning your trip…"):
                if "agent" not in st.session_state:
                    st.session_state.agent = build_agent()
                result = run_agent(st.session_state.agent, question, thread_id=st.session_state.thread)
        except Exception as exc:
            # Avoid displaying raw exceptions that may contain credentials.
            st.error(f"Request failed ({type(exc).__name__}). Check your .env, connection and FAISS files. Try a new conversation if the error persists.")
        else:
            st.session_state.turns.append({"question": question, "result": result})
            render_answer(result)
