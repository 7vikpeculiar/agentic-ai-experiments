from __future__ import annotations
"""
supply_chain_logistics_agent.py
LangGraph workflow for a Supply Chain & Logistics Management agent,
handling inventory management, shipping operations, supplier relations, and warehouse optimization.
"""
# Mitigate mutex lock crash (threading conflicts in native libs) - must run before other imports
import os
import sys
# for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    # os.environ.setdefault(_var, "1")
from pathlib import Path

# Add project root so "from src.common..." imports work when run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import json
import operator
import builtins
from typing import Annotated, Sequence, TypedDict, Optional
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.tool import ToolMessage
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

from langchain_core.tools import tool
from langgraph.graph import StateGraph, END

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Traceloop observability: set TRACELOOP_API_KEY to enable (https://app.traceloop.com/settings/api-keys)
_traceloop_enabled = False
if os.environ.get("TRACELOOP_API_KEY"):
    try:
        from traceloop.sdk import Traceloop
        Traceloop.init(
            disable_batch=True,
            app_name="supply_chain_logistics_agent",
            resource_attributes={"service": "supply_chain", "agent": "logistics"},
        )
        _traceloop_enabled = True
        logger.info("Traceloop tracing enabled")
    except Exception as e:
        logger.warning("Traceloop init failed: %s", e)
else:
    logger.info("Traceloop disabled (set TRACELOOP_API_KEY to enable)")

def _log_to_loki(label: str, message: str) -> None:
    """Optional Loki logging; no-op if Loki unavailable."""
    try:
        from src.common.observability.loki_logger import log_to_loki
        log_to_loki(label, message)
    except Exception:
        pass

os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
os.environ.setdefault("OTEL_EXPORTER_OTLP_INSECURE", "true")

@tool
def manage_inventory(sku: str = None, **kwargs) -> str:
    """Manage inventory levels, stock replenishment, audits, and optimization strategies."""
    logger.info("[TOOL] manage_inventory sku=%s kwargs=%s", sku, kwargs)
    _log_to_loki("tool.manage_inventory", f"sku={sku}")
    return "inventory_management_initiated"

@tool
def track_shipments(origin: str = None, **kwargs) -> str:
    """Track shipment status, delays, and coordinate delivery logistics."""
    logger.info("[TOOL] track_shipments origin=%s kwargs=%s", origin, kwargs)
    _log_to_loki("tool.track_shipments", f"origin={origin}")
    return "shipment_tracking_updated"

@tool
def evaluate_suppliers(supplier_name: str = None, **kwargs) -> str:
    """Evaluate supplier performance, conduct audits, and manage supplier relationships."""
    logger.info("[TOOL] evaluate_suppliers supplier_name=%s kwargs=%s", supplier_name, kwargs)
    _log_to_loki("tool.evaluate_suppliers", f"supplier_name={supplier_name}")
    return "supplier_evaluation_complete"

@tool
def optimize_warehouse(operation_type: str = None, **kwargs) -> str:
    """Optimize warehouse operations, layout, capacity, and storage efficiency."""
    logger.info("[TOOL] optimize_warehouse operation_type=%s kwargs=%s", operation_type, kwargs)
    _log_to_loki("tool.optimize_warehouse", f"operation_type={operation_type}")
    return "warehouse_optimization_initiated"

@tool
def forecast_demand(season: str = None, **kwargs) -> str:
    """Analyze demand patterns, seasonal trends, and create forecasting models."""
    logger.info("[TOOL] forecast_demand season=%s kwargs=%s", season, kwargs)
    _log_to_loki("tool.forecast_demand", f"season={season}")
    return "demand_forecast_generated"

@tool
def manage_quality(supplier: str = None, **kwargs) -> str:
    """Manage quality control, defect tracking, and supplier quality standards."""
    logger.info("[TOOL] manage_quality supplier=%s kwargs=%s", supplier, kwargs)
    _log_to_loki("tool.manage_quality", f"supplier={supplier}")
    return "quality_management_initiated"

@tool
def arrange_shipping(shipping_type: str = None, **kwargs) -> str:
    """Arrange shipping methods, expedited delivery, and multi-modal transportation."""
    logger.info("[TOOL] arrange_shipping shipping_type=%s kwargs=%s", shipping_type, kwargs)
    _log_to_loki("tool.arrange_shipping", f"shipping_type={shipping_type}")
    return "shipping_arranged"

@tool
def coordinate_operations(operation_type: str = None, **kwargs) -> str:
    """Coordinate complex operations like cross-docking, consolidation, and transfers."""
    logger.info("[TOOL] coordinate_operations operation_type=%s kwargs=%s", operation_type, kwargs)
    _log_to_loki("tool.coordinate_operations", f"operation_type={operation_type}")
    return "operations_coordinated"

@tool
def manage_special_handling(product_type: str = None, **kwargs) -> str:
    """Handle special requirements for hazmat, cold chain, and sensitive products."""
    logger.info("[TOOL] manage_special_handling product_type=%s kwargs=%s", product_type, kwargs)
    _log_to_loki("tool.manage_special_handling", f"product_type={product_type}")
    return "special_handling_managed"

@tool
def handle_compliance(compliance_type: str = None, **kwargs) -> str:
    """Manage regulatory compliance, customs, documentation, and certifications."""
    logger.info("[TOOL] handle_compliance compliance_type=%s kwargs=%s", compliance_type, kwargs)
    _log_to_loki("tool.handle_compliance", f"compliance_type={compliance_type}")
    return "compliance_handled"

@tool
def process_returns(returned_quantity: str = None, **kwargs) -> str:
    """Process returns, reverse logistics, and product disposition."""
    logger.info("[TOOL] process_returns returned_quantity=%s kwargs=%s", returned_quantity, kwargs)
    _log_to_loki("tool.process_returns", f"returned_quantity={returned_quantity}")
    return "returns_processed"

@tool
def scale_operations(scaling_type: str = None, **kwargs) -> str:
    """Scale operations for peak seasons, capacity planning, and workforce management."""
    logger.info("[TOOL] scale_operations scaling_type=%s kwargs=%s", scaling_type, kwargs)
    _log_to_loki("tool.scale_operations", f"scaling_type={scaling_type}")
    return "operations_scaled"

@tool
def optimize_costs(cost_type: str = None, **kwargs) -> str:
    """Analyze and optimize transportation, storage, and operational costs."""
    logger.info("[TOOL] optimize_costs cost_type=%s kwargs=%s", cost_type, kwargs)
    _log_to_loki("tool.optimize_costs", f"cost_type={cost_type}")
    return "cost_optimization_initiated"

@tool
def optimize_delivery(delivery_type: str = None, **kwargs) -> str:
    """Optimize delivery routes, last-mile logistics, and sustainability initiatives."""
    logger.info("[TOOL] optimize_delivery delivery_type=%s kwargs=%s", delivery_type, kwargs)
    _log_to_loki("tool.optimize_delivery", f"delivery_type={delivery_type}")
    return "delivery_optimization_complete"

@tool
def manage_disruption(disruption_type: str = None, **kwargs) -> str:
    """Manage supply chain disruptions, contingency planning, and risk mitigation."""
    logger.info("[TOOL] manage_disruption disruption_type=%s kwargs=%s", disruption_type, kwargs)
    _log_to_loki("tool.manage_disruption", f"disruption_type={disruption_type}")
    return "disruption_managed"

@tool
def send_logistics_response(operation_id: str = None, message: str = None) -> str:
    """Send logistics updates, recommendations, or status reports to stakeholders."""
    logger.info("[TOOL] send_logistics_response operation_id=%s message=%s", operation_id, message)
    _log_to_loki("tool.send_logistics_response", f"operation_id={operation_id}, message={message}")
    return "logistics_response_sent"

TOOLS = [
    manage_inventory, track_shipments, evaluate_suppliers, optimize_warehouse,
    forecast_demand, manage_quality, arrange_shipping, coordinate_operations,
    manage_special_handling, handle_compliance, process_returns, scale_operations,
    optimize_costs, optimize_delivery, manage_disruption, send_logistics_response
]

# Use Ollama (requires: pip install langchain-ollama, and ollama run llama3.1)
logger.info("Loading LLM (Ollama llama3.1:8b) with %d tools...", len(TOOLS))
from langchain_ollama import ChatOllama
llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0.0,
    callbacks=[StreamingStdOutCallbackHandler()],
).bind_tools(TOOLS)
logger.info("LLM ready (model=llama3.1:8b, %d tools bound)", len(TOOLS))

class AgentState(TypedDict):
    operation: Optional[dict]  # Supply chain operation information
    messages: Annotated[Sequence[BaseMessage], operator.add]

def call_model(state: AgentState):
    history = state["messages"]
    logger.info("call_model invoked with %d messages", len(history))

    # Handle missing or incomplete operation data gracefully
    operation = state.get("operation", {})
    if not operation:
        operation = {"operation_id": "UNKNOWN", "type": "general", "priority": "medium", "status": "active"}
    
    operation_json = json.dumps(operation, ensure_ascii=False)
    system_prompt = (
        "You are an experienced Supply Chain & Logistics Management professional.\n"
        "Your expertise covers:\n"
        "- Inventory management and demand forecasting\n"
        "- Transportation and shipping optimization\n"
        "- Supplier relationship management and evaluation\n"
        "- Warehouse operations and capacity planning\n"
        "- Quality control and compliance management\n"
        "- Cost optimization and operational efficiency\n"
        "- Risk management and disruption response\n"
        "- Sustainability and green logistics initiatives\n"
        "\n"
        "When managing supply chain operations:\n"
        "  1) Analyze the logistics challenge or opportunity\n"
        "  2) Call the appropriate supply chain management tool\n"
        "  3) Follow up with send_logistics_response to provide recommendations\n"
        "  4) Consider cost, efficiency, quality, and sustainability impacts\n"
        "  5) Prioritize customer satisfaction and business continuity\n"
        "\n"
        "Always balance cost optimization with service quality and risk mitigation.\n\n"
        f"OPERATION: {operation_json}"
    )

    full = [SystemMessage(content=system_prompt)] + history

    first: ToolMessage | BaseMessage = llm.invoke(full)
    messages = [first]

    if getattr(first, "tool_calls", None):
        logger.info("Model requested %d tool call(s)", len(first.tool_calls))
        for tc in first.tool_calls:
            logger.info("[TOOL_CALL] %s args=%s", tc.get("name"), tc.get("args"))
            fn = next(t for t in TOOLS if t.name == tc['name'])
            out = fn.invoke(tc["args"])
            messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))

        second = llm.invoke(full + messages)
        messages.append(second)

    return {"messages": messages}

def construct_graph():
    g = StateGraph(AgentState)
    g.add_node("assistant", call_model)
    g.set_entry_point("assistant")
    return g.compile()

graph = construct_graph()
print(graph.get_graph().draw_ascii())
if __name__ == "__main__":
    logger.info("=== Supply Chain Logistics Agent ===")
    example = {"operation_id": "OP-12345", "type": "inventory_management", "priority": "high", "location": "Warehouse A"}
    convo = [HumanMessage(content="We're running critically low on SKU-12345. Current stock is 50 units but we have 200 units on backorder. What's our reorder strategy?")]
    logger.info("Invoking graph with operation=%s", example.get("operation_id"))
    result = graph.invoke({"operation": example, "messages": convo})
    logger.info("Graph completed with %d messages", len(result["messages"]))
    for m in result["messages"]:
        content = getattr(m, "content", None) or str(m)
        logger.info("%s: %s", m.type, str(content)[:200])
        print(f"{m.type}: {content}") 