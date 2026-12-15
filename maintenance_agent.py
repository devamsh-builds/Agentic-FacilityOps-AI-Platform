"""Step 4 (Milestone 2) - THE MAINTENANCE AGENT, built with LangGraph.

Follows the same architecture as agent.py:
  START -> [agent] --(wants a tool?)--> [tools] --> back to [agent] ... --> END
Includes offline_maintenance_briefing() when GOOGLE_API_KEY / GEMINI_API_KEY is not set."""
import json
import os
import numpy as np
import maintenance as M
from maintenance_data import add_alert, add_maintenance_record

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")


def get_key():
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


SYSTEM = (
    "You are the Predictive Maintenance Agent of a smart-facility operations platform. "
    "Use your tools to inspect asset health scores, sensor anomalies, predicted failure dates, "
    "and work orders. Never invent numbers. Answer concisely for a facility manager: "
    "highlight critical/warning assets first, then 2-4 concrete maintenance actions."
)


def _py(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return str(o)


class MaintenanceAgent:
    def __init__(self, health_df, maint_df, alerts_df=None):
        self.health_df = health_df
        self.maint_df = maint_df
        self.alerts_df = alerts_df
        self._graph = None

    def run_tool(self, name, args):
        args = args or {}
        if name == "get_asset_health_summary":
            kpis = M.maintenance_kpis(self.health_df, self.maint_df)
            dist = M.health_distribution(self.health_df).to_dict("index")
            at_risk = self.health_df[self.health_df["condition"].isin(["Critical", "Warning"])][
                ["asset_name", "asset_type", "health_score", "condition", "failure_risk_pct",
                 "days_to_maintenance", "predicted_maint_date", "primary_issue"]
            ].to_dict("records")
            return {"kpis": kpis, "distribution": dist, "at_risk_assets": at_risk}

        if name == "get_asset_details":
            query = str(args.get("asset_name", "")).strip().lower()
            match = self.health_df[self.health_df["asset_name"].str.lower().str.contains(query, na=False)]
            if match.empty:
                return {"error": f"No asset matching '{args.get('asset_name')}'"}
            return match.to_dict("records")

        if name == "get_maintenance_schedule":
            top_n = int(args.get("top_n", 8) or 8)
            sched = M.maintenance_schedule(self.health_df).head(top_n)
            return sched.to_dict("records")

        if name == "get_maintenance_tickets":
            return self.maint_df.head(20).to_dict("records")

        if name == "create_work_order":
            asset_name = str(args.get("asset_name", "")).strip()
            match = self.health_df[self.health_df["asset_name"].str.lower() == asset_name.lower()]
            if match.empty:
                match = self.health_df[self.health_df["asset_name"].str.lower().str.contains(asset_name.lower(), na=False)]
            if match.empty:
                return {"error": f"Asset '{asset_name}' not found"}
            row = match.iloc[0]
            issue = str(args.get("issue_type") or row["primary_issue"])
            m_date = str(args.get("maintenance_date") or row["predicted_maint_date"])
            mid = add_maintenance_record(int(row["asset_id"]), issue, m_date, status="Scheduled")
            aid = add_alert(f"Work Order #{mid}: {row['asset_name']} ({issue})",
                            severity="High" if row["condition"] == "Critical" else "Medium")
            return {"created_maintenance_id": mid, "created_alert_id": aid,
                    "asset_name": row["asset_name"], "issue_type": issue,
                    "maintenance_date": m_date, "status": "Scheduled"}

        return {"error": f"unknown tool {name}"}

    def _build_graph(self):
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.messages import SystemMessage
        from langchain_core.tools import tool
        from langgraph.graph import END, START, MessagesState, StateGraph
        from langgraph.prebuilt import ToolNode, tools_condition

        def call(name, **kw):
            return json.dumps(self.run_tool(name, kw), default=_py)

        @tool
        def get_asset_health_summary() -> str:
            """Fleet-wide maintenance KPIs, condition distribution (Excellent/Good/Warning/Critical), and all at-risk assets."""
            return call("get_asset_health_summary")

        @tool
        def get_asset_details(asset_name: str) -> str:
            """Detailed health score, vibration, temperature, fault count, and failure risk for a specific asset."""
            return call("get_asset_details", asset_name=asset_name)

        @tool
        def get_maintenance_schedule(top_n: int = 8) -> str:
            """Upcoming predicted maintenance schedule sorted by urgency (days to maintenance)."""
            return call("get_maintenance_schedule", top_n=top_n)

        @tool
        def get_maintenance_tickets() -> str:
            """Existing maintenance work orders (Open, Scheduled, Completed)."""
            return call("get_maintenance_tickets")

        @tool
        def create_work_order(asset_name: str, issue_type: str = "", maintenance_date: str = "") -> str:
            """Create a new scheduled maintenance work order and alert for an asset."""
            return call("create_work_order", asset_name=asset_name,
                        issue_type=issue_type, maintenance_date=maintenance_date)

        tools = [get_asset_health_summary, get_asset_details, get_maintenance_schedule,
                 get_maintenance_tickets, create_work_order]
        llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=get_key(), temperature=0).bind_tools(tools)

        def agent_node(state: MessagesState):
            return {"messages": [llm.invoke([SystemMessage(content=SYSTEM)] + state["messages"])]}

        g = StateGraph(MessagesState)
        g.add_node("agent", agent_node)
        g.add_node("tools", ToolNode(tools))
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", tools_condition)
        g.add_edge("tools", "agent")
        return g.compile()

    def ask(self, question):
        from langchain_core.messages import HumanMessage
        if self._graph is None:
            self._graph = self._build_graph()
        result = self._graph.invoke({"messages": [HumanMessage(content=question)]}, {"recursion_limit": 12})
        steps = [f"{tc['name']}({tc['args']})" for m in result["messages"]
                 for tc in (getattr(m, "tool_calls", None) or [])]
        content = result["messages"][-1].content
        if isinstance(content, list):
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return content, steps


def offline_maintenance_briefing(health_df, maint_df):
    """Rule-based fallback when no API key is set."""
    k = M.maintenance_kpis(health_df, maint_df)
    lines = [
        f"Monitoring {k['assets_monitored']} assets | Avg Health: {k['avg_health_score']}/100 | "
        f"Predicted Failures/Warnings: {k['predicted_failures']} ({k['critical_assets']} Critical).",
        f"Active work orders: {k['open_tickets']} | Est. downtime reduction: {k['downtime_reduction_pct']}%.",
    ]
    for r in M.maintenance_recommendations(health_df, maint_df):
        lines.append(f"[{r['priority']}] {r['category']}: {r['finding']} -> {r['action']}")
    return "\n".join(lines)
