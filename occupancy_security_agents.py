"""Step 4 (Milestone 3) - OCCUPANCY AGENT & SECURITY AGENT, built with LangGraph.

Both follow the same architecture as agent.py and maintenance_agent.py:
  START -> [agent] --(wants a tool?)--> [tools] --> back to [agent] ... --> END
Includes offline_*_briefing() fallbacks when GOOGLE_API_KEY / GEMINI_API_KEY is not set."""
import json
import os
import numpy as np
import occupancy_security as OS
from occupancy_security_data import add_security_alert

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")


def get_key():
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def _py(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return str(o)


def _run_langgraph(system_prompt, tools, question):
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import HumanMessage, SystemMessage
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=get_key(), temperature=0).bind_tools(tools)

    def agent_node(state: MessagesState):
        return {"messages": [llm.invoke([SystemMessage(content=system_prompt)] + state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    graph = g.compile()

    result = graph.invoke({"messages": [HumanMessage(content=question)]}, {"recursion_limit": 12})
    steps = [f"{tc['name']}({tc['args']})" for m in result["messages"]
             for tc in (getattr(m, "tool_calls", None) or [])]
    content = result["messages"][-1].content
    if isinstance(content, list):
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content, steps


# ==================== OCCUPANCY AGENT ====================
OCC_SYSTEM = (
    "You are the Occupancy Intelligence Agent of a smart-facility operations platform. "
    "Use your tools to analyze room/zone utilization, overcrowding events, and occupancy forecasts. "
    "Never invent numbers. Answer concisely for a facility manager with key findings and 2-4 space optimization actions."
)


class OccupancyAgent:
    def __init__(self, occ_df, sec_df):
        self.occ_df = occ_df
        self.sec_df = sec_df

    def run_tool(self, name, args):
        args = args or {}
        if name == "get_occupancy_summary":
            return {
                **OS.occupancy_kpis(self.occ_df, self.sec_df),
                "forecast_accuracy_pct": OS.occupancy_forecast_accuracy(self.occ_df),
            }
        if name == "get_zone_utilization":
            return OS.zone_utilization(self.occ_df).to_dict("records")
        if name == "get_overcrowding_events":
            return OS.overcrowding_events(self.occ_df).head(10).to_dict("records")
        if name == "forecast_occupancy_demand":
            days = int(args.get("days", 3) or 3)
            fc = OS.forecast_occupancy(self.occ_df, days=days)
            return {
                "days": days,
                "peak_predicted_occupancy": int(fc.max()),
                "peak_hour": str(fc.idxmax()),
                "avg_predicted_occupancy": round(float(fc.mean()), 1),
                "backtest_accuracy_pct": OS.occupancy_forecast_accuracy(self.occ_df),
            }
        return {"error": f"unknown tool {name}"}

    def ask(self, question):
        from langchain_core.tools import tool

        def call(name, **kw):
            return json.dumps(self.run_tool(name, kw), default=_py)

        @tool
        def get_occupancy_summary() -> str:
            """Building-wide occupancy rate, peak count, overcrowding count, active visitors, and forecast accuracy."""
            return call("get_occupancy_summary")

        @tool
        def get_zone_utilization() -> str:
            """Per-zone average occupancy, peak occupancy, capacity, utilization percentage, and overcrowding count."""
            return call("get_zone_utilization")

        @tool
        def get_overcrowding_events() -> str:
            """Most recent overcrowding events where occupancy exceeded zone capacity."""
            return call("get_overcrowding_events")

        @tool
        def forecast_occupancy_demand(days: int = 3) -> str:
            """Forecast building occupancy for the next N days with peak hour and back-test accuracy."""
            return call("forecast_occupancy_demand", days=days)

        return _run_langgraph(
            OCC_SYSTEM,
            [get_occupancy_summary, get_zone_utilization, get_overcrowding_events, forecast_occupancy_demand],
            question,
        )


def offline_occupancy_briefing(occ_df, sec_df):
    k = OS.occupancy_kpis(occ_df, sec_df)
    acc = OS.occupancy_forecast_accuracy(occ_df)
    lines = [
        f"Avg Occupancy Rate: {k['avg_occupancy_rate_pct']}% | Peak: {k['peak_occupancy']}/{k['total_capacity']} | "
        f"Overcrowding Events: {k['overcrowding_events']} | Forecast Accuracy: {acc}%.",
    ]
    for _, r in OS.zone_utilization(occ_df).iterrows():
        lines.append(f"- {r['zone']}: {r['utilization_pct']}% avg utilization (peak {r['peak_occupancy']}/{r['capacity']})")
    return "\n".join(lines)


# ==================== SECURITY AGENT ====================
SEC_SYSTEM = (
    "You are the Security Operations Agent of a smart-facility operations platform. "
    "Use your tools to inspect access control logs, unauthorized access attempts, CCTV/tailgating events, "
    "and trigger security alerts when needed. Never invent numbers. Answer concisely with findings and 2-4 actions."
)


class SecurityAgent:
    def __init__(self, sec_df, alerts_df=None):
        self.sec_df = sec_df
        self.alerts_df = alerts_df

    def run_tool(self, name, args):
        args = args or {}
        if name == "get_security_summary":
            return {
                "total_events": int(len(self.sec_df)),
                "by_type": OS.security_breakdown(self.sec_df).to_dict("records"),
                "by_severity": self.sec_df["severity"].value_counts().to_dict(),
            }
        if name == "get_recent_security_events":
            sev = args.get("severity")
            df = self.sec_df
            if sev:
                df = df[df["severity"].str.lower() == str(sev).lower()]
            return df.head(12).to_dict("records")
        if name == "get_security_alerts":
            if self.alerts_df is None or self.alerts_df.empty:
                return []
            sec_al = self.alerts_df[self.alerts_df["alert_type"].str.startswith("Security Alert:", na=False)]
            return sec_al.head(12).to_dict("records")
        if name == "trigger_security_alert":
            etype = str(args.get("event_type") or "Security Incident")
            sev = str(args.get("severity") or "High")
            ev_id, al_id = add_security_alert(etype, severity=sev)
            return {"logged_event_id": ev_id, "created_alert_id": al_id, "event_type": etype, "severity": sev}
        return {"error": f"unknown tool {name}"}

    def ask(self, question):
        from langchain_core.tools import tool

        def call(name, **kw):
            return json.dumps(self.run_tool(name, kw), default=_py)

        @tool
        def get_security_summary() -> str:
            """Total security events broken down by event type and severity."""
            return call("get_security_summary")

        @tool
        def get_recent_security_events(severity: str = "") -> str:
            """Recent access control, CCTV, visitor, and unauthorized access events (optionally filtered by severity)."""
            return call("get_recent_security_events", severity=severity)

        @tool
        def get_security_alerts() -> str:
            """Active high/critical security alerts generated by the platform."""
            return call("get_security_alerts")

        @tool
        def trigger_security_alert(event_type: str, severity: str = "High") -> str:
            """Log a new security incident and generate an active security alert."""
            return call("trigger_security_alert", event_type=event_type, severity=severity)

        return _run_langgraph(
            SEC_SYSTEM,
            [get_security_summary, get_recent_security_events, get_security_alerts, trigger_security_alert],
            question,
        )


def offline_security_briefing(sec_df):
    total = len(sec_df)
    unauth = int(sec_df["event_type"].isin(["Unauthorized Access Attempt", "After-Hours Door Forced"]).sum())
    tail = int((sec_df["event_type"] == "Tailgating Detected").sum())
    visitors = int((sec_df["event_type"] == "Visitor Check-In").sum())
    lines = [
        f"Total Security Events: {total} | Unauthorized/Forced Door: {unauth} | Tailgating: {tail} | Visitor Check-Ins: {visitors}.",
    ]
    high = sec_df[sec_df["severity"].isin(["High", "Critical"])].head(5)
    for _, r in high.iterrows():
        lines.append(f"[{r['severity']}] {r['event_type']} at {r['timestamp']}")
    return "\n".join(lines)
