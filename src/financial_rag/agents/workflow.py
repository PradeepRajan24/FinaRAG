"""LangGraph workflow for financial analysis."""

from typing import TypedDict, List, Dict, Any, Optional
from typing_extensions import Annotated
import operator
import structlog

from ..schemas import TaskPlan, AgentOutput, VerificationResult

logger = structlog.get_logger()


class FinancialAnalysisState(TypedDict):
    """State for financial analysis workflow."""

    # Input
    query: str
    session_id: str
    filters: Optional[Dict[str, Any]]

    # Task decomposition
    task_plan: Optional[TaskPlan]

    # Retrieval
    chunks: Annotated[List[Dict[str, Any]], operator.add]

    # Extraction
    extracted_data: Dict[str, Any]

    # Calculation
    calculated_metrics: Dict[str, Any]

    # Analysis
    trends: Dict[str, Any]
    risks: List[Dict[str, Any]]

    # Synthesis
    recommendation: Dict[str, Any]

    # Verification
    verification_result: Optional[VerificationResult]

    # Error tracking
    errors: Annotated[List[str], operator.add]

    # Metadata
    metadata: Dict[str, Any]



from langgraph.graph import StateGraph, END
import json
import hashlib

from .granite_client import GraniteClient
from .tools import CalculatorTool, TableQueryTool, RetrievalTool
from .prompts import (
    GRANITE_SYSTEM_PROMPT,
    TASK_DECOMPOSER_PROMPT,
    EXTRACT_NUMBERS_PROMPT,
    CALCULATE_METRICS_PROMPT,
    ANALYZE_TRENDS_PROMPT,
    IDENTIFY_RISKS_PROMPT,
    SYNTHESIZE_RECOMMENDATION_PROMPT,
)
from ..config import settings
from ..cache.redis_cache import RedisCache


class FinancialAnalysisWorkflow:
    """LangGraph workflow for financial analysis."""

    def __init__(self):
        """Initialize workflow."""
        self.granite_client = GraniteClient(settings)
        self.cache = RedisCache()
        self.calculator = CalculatorTool()
        self.table_query = TableQueryTool()
        self.retrieval = RetrievalTool()

        # Build workflow
        self.app = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        """Build LangGraph workflow."""
        workflow = StateGraph(FinancialAnalysisState)

        # Add nodes
        workflow.add_node("parse_query", self.parse_query_node)
        workflow.add_node("retrieve_data", self.retrieve_data_node)
        workflow.add_node("extract_numbers", self.extract_numbers_node)
        workflow.add_node("calculate_metrics", self.calculate_metrics_node)
        workflow.add_node("analyze_trends", self.analyze_trends_node)
        workflow.add_node("identify_risks", self.identify_risks_node)
        workflow.add_node("synthesize", self.synthesize_recommendation_node)
        workflow.add_node("verify", self.verify_output_node)

        # Define edges (linear flow)
        workflow.set_entry_point("parse_query")
        workflow.add_edge("parse_query", "retrieve_data")
        workflow.add_edge("retrieve_data", "extract_numbers")
        workflow.add_edge("extract_numbers", "calculate_metrics")
        workflow.add_edge("calculate_metrics", "analyze_trends")
        workflow.add_edge("analyze_trends", "identify_risks")
        workflow.add_edge("identify_risks", "synthesize")
        workflow.add_edge("synthesize", "verify")
        workflow.add_edge("verify", END)

        return workflow.compile()

    async def parse_query_node(self, state: FinancialAnalysisState) -> dict:
        """Node 1: Parse query and decompose into tasks."""
        logger.info("parse_query_node_start", query=state["query"])

        try:
            # Generate cache key
            query_hash = hashlib.sha256(state["query"].encode()).hexdigest()[:16]
            cache_key = f"task_plan:{query_hash}"

            # Check cache
            cached = await self.cache.get(cache_key)
            if cached:
                logger.info("task_plan_cache_hit")
                task_plan = TaskPlan.parse_raw(cached)
                return {"task_plan": task_plan}

            # Generate task plan
            prompt = TASK_DECOMPOSER_PROMPT.format(query=state["query"])
            response = await self.granite_client.generate(prompt, GRANITE_SYSTEM_PROMPT)

            if not response.success:
                logger.error("task_decomposition_failed", error=response.error)
                return {"errors": [f"Task decomposition failed: {response.error}"]}

            # Parse response
            task_plan = TaskPlan.parse_raw(response.content)

            # Cache result
            await self.cache.set(cache_key, response.content, ttl=43200)  # 12h

            logger.info("parse_query_node_complete", tasks=len(task_plan.tasks))
            return {"task_plan": task_plan}

        except Exception as e:
            logger.error("parse_query_node_error", error=str(e))
            return {"errors": [f"Parse query error: {str(e)}"]}


    async def retrieve_data_node(self, state: FinancialAnalysisState) -> dict:
        """Node 2: Retrieve relevant chunks."""
        logger.info("retrieve_data_node_start")

        try:
            # Use retrieval tool
            result = await self.retrieval.execute(
                subquery=state["query"],
                k=10,
                filters=state.get("filters"),
            )

            if not result.success:
                logger.error("retrieval_failed", error=result.error)
                return {"errors": [f"Retrieval failed: {result.error}"]}

            logger.info("retrieve_data_node_complete", chunks=len(result.result))
            return {"chunks": result.result}

        except Exception as e:
            logger.error("retrieve_data_node_error", error=str(e))
            return {"errors": [f"Retrieve data error: {str(e)}"]}

    async def extract_numbers_node(self, state: FinancialAnalysisState) -> dict:
        """Node 3: Extract financial metrics from chunks."""
        logger.info("extract_numbers_node_start")

        try:
            # Format chunks for prompt
            chunks_str = json.dumps(state["chunks"][:5], indent=2)  # Limit context
            metrics_needed = "revenue, net_income, gross_margin, operating_expenses"

            prompt = EXTRACT_NUMBERS_PROMPT.format(
                chunks=chunks_str,
                metrics_needed=metrics_needed,
            )

            response = await self.granite_client.generate(prompt, GRANITE_SYSTEM_PROMPT)

            if not response.success:
                logger.error("extract_numbers_failed", error=response.error)
                return {"errors": [f"Extract numbers failed: {response.error}"]}

            # Parse JSON response
            extracted_data = json.loads(response.content)

            logger.info("extract_numbers_node_complete", metrics=len(extracted_data))
            return {"extracted_data": extracted_data}

        except Exception as e:
            logger.error("extract_numbers_node_error", error=str(e))
            return {"errors": [f"Extract numbers error: {str(e)}"]}

    async def calculate_metrics_node(self, state: FinancialAnalysisState) -> dict:
        """Node 4: Calculate derived metrics."""
        logger.info("calculate_metrics_node_start")

        try:
            extracted_str = json.dumps(state["extracted_data"], indent=2)
            prompt = CALCULATE_METRICS_PROMPT.format(extracted_data=extracted_str)

            response = await self.granite_client.generate(prompt, GRANITE_SYSTEM_PROMPT)

            if not response.success:
                logger.error("calculate_metrics_failed", error=response.error)
                return {"errors": [f"Calculate metrics failed: {response.error}"]}

            calculated_metrics = json.loads(response.content)

            logger.info("calculate_metrics_node_complete", metrics=len(calculated_metrics))
            return {"calculated_metrics": calculated_metrics}

        except Exception as e:
            logger.error("calculate_metrics_node_error", error=str(e))
            return {"errors": [f"Calculate metrics error: {str(e)}"]}


    async def analyze_trends_node(self, state: FinancialAnalysisState) -> dict:
        """Node 5: Analyze trends in metrics."""
        logger.info("analyze_trends_node_start")

        try:
            metrics_str = json.dumps(state["calculated_metrics"], indent=2)
            prompt = ANALYZE_TRENDS_PROMPT.format(metrics=metrics_str)

            response = await self.granite_client.generate(prompt, GRANITE_SYSTEM_PROMPT)

            if not response.success:
                logger.error("analyze_trends_failed", error=response.error)
                return {"errors": [f"Analyze trends failed: {response.error}"]}

            trends = json.loads(response.content)

            logger.info("analyze_trends_node_complete")
            return {"trends": trends}

        except Exception as e:
            logger.error("analyze_trends_node_error", error=str(e))
            return {"errors": [f"Analyze trends error: {str(e)}"]}

    async def identify_risks_node(self, state: FinancialAnalysisState) -> dict:
        """Node 6: Identify risk factors."""
        logger.info("identify_risks_node_start")

        try:
            chunks_str = json.dumps(state["chunks"][:5], indent=2)
            prompt = IDENTIFY_RISKS_PROMPT.format(chunks=chunks_str)

            response = await self.granite_client.generate(prompt, GRANITE_SYSTEM_PROMPT)

            if not response.success:
                logger.error("identify_risks_failed", error=response.error)
                return {"errors": [f"Identify risks failed: {response.error}"]}

            risks_data = json.loads(response.content)
            risks = risks_data.get("risks", [])

            logger.info("identify_risks_node_complete", risks=len(risks))
            return {"risks": risks}

        except Exception as e:
            logger.error("identify_risks_node_error", error=str(e))
            return {"errors": [f"Identify risks error: {str(e)}"]}

    async def synthesize_recommendation_node(self, state: FinancialAnalysisState) -> dict:
        """Node 7: Synthesize recommendation."""
        logger.info("synthesize_recommendation_node_start")

        try:
            metrics_str = json.dumps(state["calculated_metrics"], indent=2)
            trends_str = json.dumps(state["trends"], indent=2)
            risks_str = json.dumps(state["risks"], indent=2)

            prompt = SYNTHESIZE_RECOMMENDATION_PROMPT.format(
                metrics=metrics_str,
                trends=trends_str,
                risks=risks_str,
            )

            response = await self.granite_client.generate(prompt, GRANITE_SYSTEM_PROMPT)

            if not response.success:
                logger.error("synthesize_failed", error=response.error)
                return {"errors": [f"Synthesize failed: {response.error}"]}

            recommendation = json.loads(response.content)

            logger.info("synthesize_recommendation_node_complete")
            return {"recommendation": recommendation}

        except Exception as e:
            logger.error("synthesize_recommendation_node_error", error=str(e))
            return {"errors": [f"Synthesize error: {str(e)}"]}

    async def verify_output_node(self, state: FinancialAnalysisState) -> dict:
        """Node 8: Verify output."""
        logger.info("verify_output_node_start")

        try:
            from .verifier import OutputVerifier

            verifier = OutputVerifier()

            # Build output dict for verification
            output = {
                "calculated_metrics": state["calculated_metrics"],
                "recommendation": state["recommendation"],
            }

            verification_result = await verifier.verify(
                output=output,
                metrics=state["calculated_metrics"],
                chunks=state["chunks"],
            )

            logger.info("verify_output_node_complete", verified=verification_result.verified)
            return {"verification_result": verification_result}

        except Exception as e:
            logger.error("verify_output_node_error", error=str(e))
            # Return unverified result on error
            verification_result = VerificationResult(
                verified=False,
                total_claims=0,
                verified_claims=0,
                issues=[],
                has_critical_issues=True,
            )
            return {"verification_result": verification_result, "errors": [f"Verification error: {str(e)}"]}

    async def run(self, query: str, session_id: str, filters: Optional[Dict[str, Any]] = None) -> dict:
        """Run the workflow."""
        logger.info("workflow_start", query=query, session_id=session_id)

        initial_state = {
            "query": query,
            "session_id": session_id,
            "filters": filters,
            "chunks": [],
            "extracted_data": {},
            "calculated_metrics": {},
            "trends": {},
            "risks": [],
            "recommendation": {},
            "errors": [],
            "metadata": {},
        }

        result = await self.app.ainvoke(initial_state)

        logger.info("workflow_complete", errors=len(result.get("errors", [])))
        return result
