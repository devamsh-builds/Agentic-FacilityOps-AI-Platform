"""Step 4 (Milestone 4) - COST OPTIMIZATION AGENT & FACILITY ORCHESTRATOR AGENT (LangGraph).

Follows the same LangGraph StateGraph architecture as agent.py, maintenance_agent.py,
and occupancy_security_agents.py, with offline_*_briefing() fallbacks."""
import json
import os
import numpy as np
import analytics as A
import cost_intelligence as CI
import maintenance as M
import occupancy_security as OS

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


# ==================== COST OPTIMIZATION AGENT ====================
COST_SYSTEM = (
    "You are the Cost Optimization Agent of a smart-facility operations platform. "
    "Use your tools to analyze operational expenditures in INR (₹), budget compliance, "
    "vendor utilization, and ROI opportunities. Never invent numbers. "
    "Answer concisely for a facility/finance leader with key findings and 2-4 high-ROI actions."
)


class CostOptimizationAgent:
    def __init__(self, cost_df, energy_df, health_df, occ_df, sec_df, tariff=A.TARIFF):
        self.cost_df = cost_df
        self.energy_df = energy_df
        self.health_df = health_df
        self.occ_df = occ_df
        self.sec_df = sec_df
        self.tariff = tariff

    def run_tool(self, name, args):
        if name == "get_cost_summary":
            return {
                "executive_kpis": CI.executive_kpis(
                    self.cost_df, self.energy_df, self.health_df, self.occ_df, self.sec_df, self.tariff
                ),
                "distribution": CI.cost_distribution(self.cost_df).to_dict("records"),
            }
        if name == "get_budget_compliance":
            return CI.budget_compliance(self.cost_df).to_dict("records")
        if name == "get_vendor_utilization":
            return CI.vendor_utilization_df().to_dict("records")
        if name == "get_savings_opportunities":
            return CI.savings_opportunities(
                self.energy_df, self.health_df, self.occ_df, self.cost_df, self.tariff
            ).to_dict("records")
        return {"error": f"unknown tool {name}"}

    def ask(self, question):
        from langchain_core.tools import tool

        def call(name, **kw):
            return json.dumps(self.run_tool(name, kw), default=_py)

        @tool
        def get_cost_summary() -> str:
            """90-day operational spend, annual run-rate, projected ROI, cost reduction %, and spend split by category."""
            return call("get_cost_summary")

        @tool
        def get_budget_compliance() -> str:
            """Last-30-day actual spend vs monthly budget (INR) per category and compliance status."""
            return call("get_budget_compliance")

        @tool
        def get_vendor_utilization() -> str:
            """Vendor contract amounts and utilization percentages to spot underutilized retainers."""
            return call("get_vendor_utilization")

        @tool
        def get_savings_opportunities() -> str:
            """Ranked operational cost-saving opportunities across energy, maintenance, occupancy, and vendors."""
            return call("get_savings_opportunities")

        return _run_langgraph(
            COST_SYSTEM,
            [get_cost_summary, get_budget_compliance, get_vendor_utilization, get_savings_opportunities],
            question,
        )


def offline_cost_briefing(cost_df, energy_df, health_df, occ_df, sec_df, tariff=A.TARIFF):
    ek = CI.executive_kpis(cost_df, energy_df, health_df, occ_df, sec_df, tariff=tariff)
    opps = CI.savings_opportunities(energy_df, health_df, occ_df, cost_df, tariff=tariff)
    lines = [
        f"90-Day Spend: ₹{ek['total_90d_spend_inr']:,.0f} | Projected Annual ROI: ₹{ek['roi_generated_inr']:,.0f} "
        f"({ek['cost_reduction_pct']}% reduction) | Budget OK: {ek['budget_categories_ok']}.",
    ]
    for _, r in opps.iterrows():
        lines.append(f"[{r['priority']}] {r['opportunity']} (~₹{r['annual_savings_inr']:,.0f}/yr) -> {r['action']}")
    return "\n".join(lines)


# ==================== FACILITY INTELLIGENCE ORCHESTRATOR ====================
ORCH_SYSTEM = (
    "You are the Facility Intelligence Orchestrator coordinating Energy, Maintenance, Occupancy, Security, "
    "and Cost Optimization agents. Use your tools to synthesize cross-domain insights, overall Facility Health Score, "
    "active risks, and ROI roadmap. Never invent numbers. Give an executive briefing with prioritized actions."
)


class FacilityOrchestratorAgent:
    def __init__(self, cost_df, energy_df, health_df, maint_df, occ_df, sec_df, alerts_df, tariff=A.TARIFF):
        self.cost_df = cost_df
        self.energy_df = energy_df
        self.health_df = health_df
        self.maint_df = maint_df
        self.occ_df = occ_df
        self.sec_df = sec_df
        self.alerts_df = alerts_df
        self.tariff = tariff

    def run_tool(self, name, args):
        if name == "get_facility_health_score":
            score, parts = CI.facility_health_score(
                self.energy_df, self.health_df, self.occ_df, self.sec_df, self.cost_df, self.tariff
            )
            return {"overall_facility_health": score, "domain_scores": parts}
        if name == "get_cross_domain_briefing":
            return {
                "energy": A.kpis(self.energy_df, self.tariff),
                "maintenance": M.maintenance_kpis(self.health_df, self.maint_df),
                "occupancy_security": OS.occupancy_kpis(self.occ_df, self.sec_df),
                "executive_cost": CI.executive_kpis(
                    self.cost_df, self.energy_df, self.health_df, self.occ_df, self.sec_df, self.tariff
                ),
            }
        if name == "get_top_risks_and_alerts":
            crit_assets = self.health_df[self.health_df["condition"].isin(["Critical", "Warning"])][
                ["asset_name", "condition", "health_score", "predicted_maint_date"]
            ].to_dict("records")
            recent_alerts = self.alerts_df.head(8).to_dict("records") if self.alerts_df is not None else []
            return {"at_risk_assets": crit_assets, "recent_alerts": recent_alerts}
        if name == "get_roi_roadmap":
            return CI.savings_opportunities(
                self.energy_df, self.health_df, self.occ_df, self.cost_df, self.tariff
            ).to_dict("records")
        return {"error": f"unknown tool {name}"}

    def ask(self, question):
        from langchain_core.tools import tool

        def call(name, **kw):
            return json.dumps(self.run_tool(name, kw), default=_py)

        @tool
        def get_facility_health_score() -> str:
            """Overall composite Facility Health Score (0-100) and domain sub-scores."""
            return call("get_facility_health_score")

        @tool
        def get_cross_domain_briefing() -> str:
            """Aggregated KPIs from Energy, Maintenance, Occupancy, Security, and Cost domains."""
            return call("get_cross_domain_briefing")

        @tool
        def get_top_risks_and_alerts() -> str:
            """Critical/warning assets and most recent active facility alerts."""
            return call("get_top_risks_and_alerts")

        @tool
        def get_roi_roadmap() -> str:
            """Prioritized cross-domain cost-saving opportunities and annual ROI in INR."""
            return call("get_roi_roadmap")

        return _run_langgraph(
            ORCH_SYSTEM,
            [get_facility_health_score, get_cross_domain_briefing, get_top_risks_and_alerts, get_roi_roadmap],
            question,
        )


def offline_orchestrator_briefing(cost_df, energy_df, health_df, maint_df, occ_df, sec_df, tariff=A.TARIFF):
    return CI.generate_intelligence_report(
        cost_df, energy_df, health_df, maint_df, occ_df, sec_df, tariff=tariff
    )
