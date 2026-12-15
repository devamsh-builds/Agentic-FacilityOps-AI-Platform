"""Step 4 - THE ENERGY AGENT, built with LangGraph.

Graph:   START -> [agent] --(wants a tool?)--> [tools] --> back to [agent] ... --> END
  agent = Gemini (via langchain-google-genai) that decides what to do next
  tools = our own Python functions (analytics + anomaly detector)
Brain = Google Gemini (free tier). Set GOOGLE_API_KEY (or GEMINI_API_KEY). Without a key, offline_briefing() gives a rule-based summary."""
import json
import os
import numpy as np
import pandas as pd
import analytics as A

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")  # if "model not found": try gemini-flash-latest


def get_key():
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

SYSTEM = ("You are the Energy Agent of a smart-facility operations platform. Use the tools to get facts, "
          "never invent numbers. Answer concisely for a facility manager: findings first, then 2-4 concrete actions.")


def _py(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    return str(o)


def _window(d, days):
    return d[d.timestamp >= d.timestamp.max() - pd.Timedelta(days=int(days or 7))]


class EnergyAgent:
    def __init__(self, detected_df):
        self.d = detected_df
        self._graph = None

    # ---- the tool implementations (plain Python, no AI) ----
    def run_tool(self, name, args):
        args = args or {}
        if name == "get_energy_summary":
            w = _window(self.d, args.get("days", 7))
            return {**A.kpis(w), "usage_split_pct": A.breakdown(w).to_dict(),
                    "peak_hours_avg_kwh": {f"{h:02d}:00": v for h, v in A.peak_hours(w).items()}}
        if name == "detect_anomalies":
            w = _window(self.d, args.get("days", 7))
            f = w[w.flagged]
            recent = f.sort_values("timestamp").tail(8)[["timestamp", "reason", "electricity_usage", "expected", "excess_kwh"]]
            return {"count": len(f), "by_type": f.reason.value_counts().to_dict(), "recent": recent.to_dict("records")}
        if name == "forecast_demand":
            f = A.forecast(self.d, int(args.get("days", 3)))
            return {"total_kwh": float(f.sum()), "peak_hour": str(f.idxmax()), "peak_kwh": float(f.max()),
                    "backtest_error_pct": A.forecast_mape(self.d)}
        if name == "get_recommendations":
            return A.recommendations(self.d)
        return {"error": f"unknown tool {name}"}

    # ---- LangGraph wiring ----
    def _build_graph(self):
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.messages import SystemMessage
        from langchain_core.tools import tool
        from langgraph.graph import END, START, MessagesState, StateGraph
        from langgraph.prebuilt import ToolNode, tools_condition

        def call(name, **kw):
            return json.dumps(self.run_tool(name, kw), default=_py)

        @tool
        def get_energy_summary(days: int = 7) -> str:
            """Totals for the last N days: kWh, cost, wasted energy, efficiency score, carbon, water, usage split by HVAC/lighting/equipment, and peak hours."""
            return call("get_energy_summary", days=days)

        @tool
        def detect_anomalies(days: int = 7) -> str:
            """Anomalies flagged by the ML detector in the last N days: counts by type and the most recent events."""
            return call("detect_anomalies", days=days)

        @tool
        def forecast_demand(days: int = 3) -> str:
            """Forecast electricity demand for the next N days: total kWh, peak hour, and back-test error."""
            return call("forecast_demand", days=days)

        @tool
        def get_recommendations() -> str:
            """Energy-saving recommendations derived from the anomalies and usage patterns."""
            return call("get_recommendations")

        tools = [get_energy_summary, detect_anomalies, forecast_demand, get_recommendations]
        llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=get_key(), temperature=0).bind_tools(tools)

        def agent_node(state: MessagesState):
            return {"messages": [llm.invoke([SystemMessage(content=SYSTEM)] + state["messages"])]}

        g = StateGraph(MessagesState)
        g.add_node("agent", agent_node)
        g.add_node("tools", ToolNode(tools))
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", tools_condition)  # tool call -> "tools", otherwise -> END
        g.add_edge("tools", "agent")
        return g.compile()

    def ask(self, question):
        """Returns (answer_text, steps) where steps lists the tools the agent chose to call."""
        from langchain_core.messages import HumanMessage
        if self._graph is None:
            self._graph = self._build_graph()
        result = self._graph.invoke({"messages": [HumanMessage(content=question)]}, {"recursion_limit": 12})
        steps = [f"{tc['name']}({tc['args']})" for m in result["messages"] for tc in (getattr(m, "tool_calls", None) or [])]
        content = result["messages"][-1].content
        if isinstance(content, list):
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return content, steps


def offline_briefing(d):
    """Rule-based fallback (no API key needed)."""
    k = A.kpis(d)
    lines = [f"Total consumption {k['total_kwh']:,.0f} kWh (cost {k['cost']:,.0f}); efficiency score {k['efficiency_score']}%.",
             f"{k['anomalies']} anomalies detected, wasting about {k['wasted_kwh']:,.0f} kWh."]
    lines += [f"[{r['priority']}] {r['category']}: {r['finding']} -> {r['action']}" for r in A.recommendations(d)]
    return "\n".join(lines)
