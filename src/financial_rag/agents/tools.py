"""Agent tools for financial analysis."""

import ast
import operator
import asyncio
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field
import structlog
from sqlalchemy import text

from ..database.session import AsyncSessionLocal
from ..database.models import Chunk

logger = structlog.get_logger()


@dataclass
class ToolResult:
    """Tool execution result."""

    success: bool
    result: Any
    error: Optional[str] = None
    execution_time_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class CalculatorTool:
    """Sandboxed calculator for financial computations."""

    # Allowed operations for security
    ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.Mod: operator.mod,
    }

    # Allowed functions
    ALLOWED_FUNCTIONS = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "len": len,
    }

    async def execute(self, expression: str, timeout: float = 5.0) -> ToolResult:
        """
        Execute mathematical expression safely.

        Args:
            expression: Math expression (e.g., "(89.5 - 82.9) / 82.9 * 100")
            timeout: Execution timeout in seconds

        Returns:
            ToolResult with calculation result
        """
        logger.info("calculator_execute", expression=expression)

        try:
            # Run with timeout
            result = await asyncio.wait_for(
                self._execute_sync(expression),
                timeout=timeout,
            )

            logger.info("calculator_success", expression=expression, result=result)

            return ToolResult(
                success=True,
                result=float(result),
                metadata={"expression": expression},
            )

        except asyncio.TimeoutError:
            logger.error("calculator_timeout", expression=expression, timeout=timeout)
            return ToolResult(
                success=False,
                result=None,
                error=f"Calculation timeout after {timeout}s",
            )

        except Exception as e:
            logger.error("calculator_error", expression=expression, error=str(e))
            return ToolResult(
                success=False,
                result=None,
                error=f"Calculation error: {str(e)}",
            )

    async def _execute_sync(self, expression: str) -> float:
        """
        Execute expression synchronously (wrapped in async).

        Args:
            expression: Math expression

        Returns:
            Calculation result
        """
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._evaluate_expression, expression)

    def _evaluate_expression(self, expression: str) -> float:
        """
        Evaluate expression using AST parsing.

        Args:
            expression: Math expression

        Returns:
            Calculation result

        Raises:
            ValueError: If expression contains unsupported operations
            SyntaxError: If expression is invalid
        """
        # Parse expression into AST
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"Invalid expression syntax: {str(e)}")

        # Evaluate safely
        result = self._eval_node(tree.body)
        return result

    def _eval_node(self, node: ast.AST) -> float:
        """
        Safely evaluate AST node.

        Args:
            node: AST node to evaluate

        Returns:
            Evaluation result

        Raises:
            ValueError: If node type is not allowed
        """
        if isinstance(node, ast.Constant):  # Numbers (Python 3.8+)
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError(f"Unsupported constant type: {type(node.value)}")

        elif isinstance(node, ast.Num):  # Numbers (Python 3.7)
            return float(node.n)

        elif isinstance(node, ast.BinOp):  # Binary operations
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op_func = self.ALLOWED_OPERATORS.get(type(node.op))

            if op_func is None:
                raise ValueError(f"Unsupported operation: {type(node.op).__name__}")

            # Handle division by zero
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("Division by zero")

            return op_func(left, right)

        elif isinstance(node, ast.UnaryOp):  # Unary operations
            operand = self._eval_node(node.operand)
            op_func = self.ALLOWED_OPERATORS.get(type(node.op))

            if op_func is None:
                raise ValueError(f"Unsupported unary operation: {type(node.op).__name__}")

            return op_func(operand)

        elif isinstance(node, ast.Call):  # Function calls
            func_name = node.func.id if isinstance(node.func, ast.Name) else None

            if func_name not in self.ALLOWED_FUNCTIONS:
                raise ValueError(f"Unsupported function: {func_name}")

            # Evaluate arguments
            args = [self._eval_node(arg) for arg in node.args]

            # Handle special cases
            if func_name == "sum":
                # sum expects an iterable
                return float(sum(args))
            elif func_name == "len":
                return float(len(args))
            else:
                return float(self.ALLOWED_FUNCTIONS[func_name](*args))

        elif isinstance(node, ast.List):  # Lists (for sum, etc.)
            return [self._eval_node(elt) for elt in node.elts]

        elif isinstance(node, ast.Tuple):  # Tuples
            return tuple(self._eval_node(elt) for elt in node.elts)

        else:
            raise ValueError(f"Unsupported AST node: {type(node).__name__}")



class TableQueryTool:
    """Query financial tables with SQL-like operations."""

    async def execute(
        self,
        table_id: str,
        operation: str,
        params: Dict[str, Any],
    ) -> ToolResult:
        """
        Query table data.

        Args:
            table_id: Chunk ID of table
            operation: "get_column", "sum", "filter", "aggregate"
            params: Operation parameters

        Returns:
            ToolResult with query result
        """
        logger.info(
            "table_query_execute",
            table_id=table_id,
            operation=operation,
            params=params,
        )

        try:
            # Get table from database
            async with AsyncSessionLocal() as session:
                result = await session.get(Chunk, table_id)

                if not result or not result.table_json:
                    return ToolResult(
                        success=False,
                        result=None,
                        error=f"Table {table_id} not found or not a table",
                    )

                table_data = result.table_json

            # Execute operation
            if operation == "get_column":
                result_data = self._get_column(table_data, params)
            elif operation == "sum":
                result_data = self._sum_column(table_data, params)
            elif operation == "filter":
                result_data = self._filter_rows(table_data, params)
            elif operation == "aggregate":
                result_data = self._aggregate(table_data, params)
            else:
                raise ValueError(f"Unsupported operation: {operation}")

            logger.info(
                "table_query_success",
                table_id=table_id,
                result_count=len(result_data) if isinstance(result_data, list) else 1,
            )

            return ToolResult(
                success=True,
                result=result_data,
                metadata={"table_id": table_id, "operation": operation},
            )

        except Exception as e:
            logger.error("table_query_error", table_id=table_id, error=str(e))
            return ToolResult(
                success=False,
                result=None,
                error=f"Table query error: {str(e)}",
            )

    def _get_column(self, table_data: Dict[str, Any], params: Dict[str, Any]) -> List[Any]:
        """Extract all values from a column."""
        column_name = params["column"]
        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])

        if column_name not in headers:
            raise ValueError(f"Column '{column_name}' not found in table")

        col_index = headers.index(column_name)
        return [row[col_index] for row in rows if len(row) > col_index]

    def _sum_column(self, table_data: Dict[str, Any], params: Dict[str, Any]) -> float:
        """Sum numeric values in a column."""
        column_values = self._get_column(table_data, params)

        # Convert to numbers and sum
        numeric_values = []
        for value in column_values:
            try:
                if isinstance(value, (int, float)):
                    numeric_values.append(value)
                elif isinstance(value, str):
                    # Try to parse as number
                    cleaned = value.replace(",", "").replace("$", "").replace("%", "").strip()
                    if cleaned:
                        numeric_values.append(float(cleaned))
            except (ValueError, TypeError):
                continue  # Skip non-numeric values

        return sum(numeric_values)

    def _filter_rows(
        self, table_data: Dict[str, Any], params: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Filter table rows by condition."""
        column_name = params["column"]
        operator_str = params.get("operator", "==")
        filter_value = params["value"]

        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])

        if column_name not in headers:
            raise ValueError(f"Column '{column_name}' not found in table")

        col_index = headers.index(column_name)
        filtered_rows = []

        for row in rows:
            if len(row) <= col_index:
                continue

            cell_value = row[col_index]

            # Apply filter condition
            if operator_str == "==" and cell_value == filter_value:
                filtered_rows.append(dict(zip(headers, row)))
            elif operator_str == "!=" and cell_value != filter_value:
                filtered_rows.append(dict(zip(headers, row)))
            elif operator_str in [">=", ">", "<=", "<"]:
                try:
                    # Convert to numbers for comparison
                    if isinstance(cell_value, str):
                        cell_value = float(
                            cell_value.replace(",", "").replace("$", "").replace("%", "").strip()
                        )
                    if isinstance(filter_value, str):
                        filter_value = float(
                            filter_value.replace(",", "").replace("$", "").replace("%", "").strip()
                        )

                    if operator_str == ">=" and cell_value >= filter_value:
                        filtered_rows.append(dict(zip(headers, row)))
                    elif operator_str == ">" and cell_value > filter_value:
                        filtered_rows.append(dict(zip(headers, row)))
                    elif operator_str == "<=" and cell_value <= filter_value:
                        filtered_rows.append(dict(zip(headers, row)))
                    elif operator_str == "<" and cell_value < filter_value:
                        filtered_rows.append(dict(zip(headers, row)))
                except (ValueError, TypeError):
                    continue

        return filtered_rows

    def _aggregate(
        self, table_data: Dict[str, Any], params: Dict[str, Any]
    ) -> Dict[str, float]:
        """Group by column and aggregate."""
        group_by = params["group_by"]
        agg_column = params["agg_column"]
        agg_func = params.get("agg_func", "sum")

        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])

        if group_by not in headers or agg_column not in headers:
            raise ValueError(f"Columns '{group_by}' or '{agg_column}' not found")

        group_index = headers.index(group_by)
        agg_index = headers.index(agg_column)

        # Group data
        groups: Dict[str, List[float]] = {}
        for row in rows:
            if len(row) <= max(group_index, agg_index):
                continue

            group_key = str(row[group_index])
            agg_value = row[agg_index]

            # Convert to number
            try:
                if isinstance(agg_value, str):
                    agg_value = float(
                        agg_value.replace(",", "").replace("$", "").replace("%", "").strip()
                    )

                if group_key not in groups:
                    groups[group_key] = []
                groups[group_key].append(float(agg_value))
            except (ValueError, TypeError):
                continue

        # Apply aggregation function
        result = {}
        for group_key, values in groups.items():
            if agg_func == "sum":
                result[group_key] = sum(values)
            elif agg_func == "avg":
                result[group_key] = sum(values) / len(values) if values else 0.0
            elif agg_func == "count":
                result[group_key] = float(len(values))
            elif agg_func == "min":
                result[group_key] = min(values) if values else 0.0
            elif agg_func == "max":
                result[group_key] = max(values) if values else 0.0
            else:
                raise ValueError(f"Unsupported aggregation function: {agg_func}")

        return result



class RetrievalTool:
    """Dynamic retrieval during agent reasoning."""

    def __init__(self):
        """Initialize retrieval tool."""
        # Lazy import to avoid circular dependencies
        self._retriever = None

    def _get_retriever(self):
        """Get retriever instance (lazy loading)."""
        if self._retriever is None:
            from ..retrieval.retriever import HybridRetriever
            self._retriever = HybridRetriever()
        return self._retriever

    async def execute(
        self,
        subquery: str,
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """
        Retrieve additional chunks during reasoning.

        Args:
            subquery: Search query
            k: Number of chunks to retrieve
            filters: Optional filters (company, fiscal_quarter)

        Returns:
            ToolResult with retrieved chunks
        """
        logger.info("retrieval_execute", subquery=subquery, k=k, filters=filters)

        try:
            retriever = self._get_retriever()
            chunks = await retriever.retrieve(
                query=subquery,
                k=k,
                filters=filters,
            )

            logger.info("retrieval_success", subquery=subquery, chunks=len(chunks))

            # Convert chunks to dict format
            chunk_dicts = [
                {
                    "id": chunk.id,
                    "content": chunk.content,
                    "chunk_type": chunk.chunk_type,
                    "metadata": chunk.metadata,
                    "score": chunk.score if hasattr(chunk, "score") else None,
                }
                for chunk in chunks
            ]

            return ToolResult(
                success=True,
                result=chunk_dicts,
                metadata={"subquery": subquery, "k": k, "filters": filters},
            )

        except Exception as e:
            logger.error("retrieval_error", subquery=subquery, error=str(e))
            return ToolResult(
                success=False,
                result=None,
                error=f"Retrieval error: {str(e)}",
            )



class SQLQueryTool:
    """Read-only SQL queries for metadata."""

    # Whitelist of allowed query templates
    ALLOWED_QUERIES = {
        "get_companies": "SELECT DISTINCT company FROM documents WHERE company IS NOT NULL",
        "get_quarters": "SELECT DISTINCT fiscal_quarter FROM documents WHERE company = :company AND fiscal_quarter IS NOT NULL ORDER BY fiscal_quarter DESC",
        "get_document_types": "SELECT DISTINCT document_type FROM documents WHERE company = :company",
        "get_documents": "SELECT id, company, fiscal_quarter, document_type, filing_date FROM documents WHERE company = :company",
        "get_document_by_id": "SELECT id, company, fiscal_quarter, document_type, filing_date, metadata FROM documents WHERE id = :doc_id",
    }

    async def execute(
        self,
        query_name: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """
        Execute read-only SQL query.

        Args:
            query_name: Name of query template from ALLOWED_QUERIES
            params: Query parameters

        Returns:
            ToolResult with query results
        """
        logger.info("sql_query_execute", query_name=query_name, params=params)

        if query_name not in self.ALLOWED_QUERIES:
            return ToolResult(
                success=False,
                result=None,
                error=f"Query '{query_name}' not in allowed list",
            )

        try:
            query_template = self.ALLOWED_QUERIES[query_name]
            params = params or {}

            async with AsyncSessionLocal() as session:
                result = await session.execute(
                    text(query_template),
                    params,
                )
                rows = result.fetchall()

                # Convert to list of dicts
                results = [dict(row._mapping) for row in rows]

            logger.info("sql_query_success", query_name=query_name, rows=len(results))

            return ToolResult(
                success=True,
                result=results,
                metadata={"query_name": query_name, "params": params},
            )

        except Exception as e:
            logger.error("sql_query_error", query_name=query_name, error=str(e))
            return ToolResult(
                success=False,
                result=None,
                error=f"SQL query error: {str(e)}",
            )
