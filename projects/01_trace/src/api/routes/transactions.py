"""
Transaction-related API endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from fastapi.responses import JSONResponse
from typing import Dict, Any, List, Optional
import logging
from datetime import datetime

from src.models.transaction_models import Transaction, EnrichedTransaction
from src.workflows.orchestrator import TRACEOrchestrator
from src.core.dependencies import get_db, get_cache
from src.tools.validation_tools import TransactionValidator
from src.utils.security import verify_api_key

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/transactions", tags=["transactions"])


@router.post("/analyze", summary="Analyze single transaction")
async def analyze_transaction(
    transaction: Transaction,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_api_key),
    enrich: bool = True,
    validate: bool = True,
):
    """
    Analyze a single transaction for risk and compliance.

    - **transaction**: Transaction data
    - **enrich**: Whether to enrich transaction data
    - **validate**: Whether to validate transaction
    """

    try:
        # Validate transaction if requested
        if validate:
            validator = TransactionValidator()
            validation_result = validator.validate_transaction(transaction.dict())

            if not validation_result["overall_valid"]:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "error": "Transaction validation failed",
                        "details": validation_result,
                    },
                )

        # Initialize orchestrator
        orchestrator = TRACEOrchestrator()

        # Execute analysis
        result = await orchestrator.process_transaction(transaction)

        # Store result in background
        background_tasks.add_task(
            store_analysis_result, transaction.transaction_id, result
        )

        return {
            "transaction_id": transaction.transaction_id,
            "analysis_id": result.get("workflow_id"),
            "status": "completed",
            "result": result,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Transaction analysis failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}",
        )


@router.post("/analyze/batch", summary="Analyze multiple transactions")
async def analyze_batch_transactions(
    transactions: List[Transaction],
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_api_key),
    parallel: bool = True,
    max_workers: int = 4,
):
    """
    Analyze multiple transactions in batch.

    - **transactions**: List of transactions
    - **parallel**: Whether to process in parallel
    - **max_workers**: Maximum parallel workers
    """

    try:
        results = []
        errors = []

        if parallel:
            # Parallel processing
            import asyncio

            tasks = []

            orchestrator = TRACEOrchestrator()

            for tx in transactions:
                task = orchestrator.process_transaction(tx)
                tasks.append(task)

            # Execute in parallel with limit
            semaphore = asyncio.Semaphore(max_workers)

            async def limited_task(task):
                async with semaphore:
                    return await task

            batch_results = await asyncio.gather(
                *[limited_task(task) for task in tasks], return_exceptions=True
            )

            for tx, result in zip(transactions, batch_results):
                if isinstance(result, Exception):
                    errors.append(
                        {"transaction_id": tx.transaction_id, "error": str(result)}
                    )
                else:
                    results.append(
                        {"transaction_id": tx.transaction_id, "result": result}
                    )

        else:
            # Sequential processing
            orchestrator = TRACEOrchestrator()

            for tx in transactions:
                try:
                    result = await orchestrator.process_transaction(tx)
                    results.append(
                        {"transaction_id": tx.transaction_id, "result": result}
                    )
                except Exception as e:
                    errors.append(
                        {"transaction_id": tx.transaction_id, "error": str(e)}
                    )

        # Store results in background
        background_tasks.add_task(store_batch_results, results)

        return {
            "total": len(transactions),
            "successful": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Batch analysis failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch analysis failed: {str(e)}",
        )


@router.get("/{transaction_id}", summary="Get transaction analysis")
async def get_transaction_analysis(
    transaction_id: str,
    api_key: str = Depends(verify_api_key),
    include_details: bool = False,
):
    """
    Get analysis results for a transaction.

    - **transaction_id**: Transaction identifier
    - **include_details**: Include detailed analysis
    """

    try:
        cache = get_cache()

        # Try cache first
        cache_key = f"analysis:{transaction_id}"
        cached_result = cache.get(cache_key)

        if cached_result:
            import json

            result = json.loads(cached_result)

            if not include_details:
                # Return summary only
                return {
                    "transaction_id": transaction_id,
                    "status": "cached",
                    "summary": {
                        "risk_score": result.get("risk_assessment", {}).get(
                            "overall_risk_score"
                        ),
                        "decision": result.get("final_decision", {}).get("decision"),
                        "timestamp": result.get("timestamp"),
                    },
                }

            return result

        # Try database
        db = get_db()
        # Database query implementation would go here

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis not found for transaction {transaction_id}",
        )

    except Exception as e:
        logger.error(f"Failed to get transaction analysis: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get analysis: {str(e)}",
        )


@router.post("/validate", summary="Validate transaction")
async def validate_transaction(
    transaction: Dict[str, Any],
    api_key: str = Depends(verify_api_key),
    customer_data: Optional[Dict[str, Any]] = None,
):
    """
    Validate a transaction without full analysis.

    - **transaction**: Transaction data
    - **customer_data**: Optional customer data for validation
    """

    try:
        validator = TransactionValidator()

        validation_result = validator.validate_transaction(
            transaction, customer_data, regulations=["aml", "kyc", "ofac"]
        )

        return {
            "transaction_id": transaction.get("transaction_id"),
            "validation_result": validation_result,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Transaction validation failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Validation failed: {str(e)}",
        )


@router.get("/status/{analysis_id}", summary="Get analysis status")
async def get_analysis_status(analysis_id: str, api_key: str = Depends(verify_api_key)):
    """
    Get status of an analysis workflow.

    - **analysis_id**: Analysis workflow identifier
    """

    try:
        # In production, this would query a workflow status store
        cache = get_cache()
        status_key = f"status:{analysis_id}"

        status_data = cache.get(status_key)

        if status_data:
            import json

            return json.loads(status_data)

        return {
            "analysis_id": analysis_id,
            "status": "unknown",
            "message": "Analysis not found or expired",
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to get analysis status: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get status: {str(e)}",
        )


async def store_analysis_result(transaction_id: str, result: Dict[str, Any]):
    """Store analysis result (background task)"""
    try:
        cache = get_cache()
        cache_key = f"analysis:{transaction_id}"

        import json

        cache.setex(cache_key, 86400, json.dumps(result))  # 24 hours TTL

        logger.info(f"Stored analysis result for {transaction_id}")
    except Exception as e:
        logger.error(f"Failed to store analysis result: {str(e)}")


async def store_batch_results(results: List[Dict[str, Any]]):
    """Store batch analysis results (background task)"""
    try:
        cache = get_cache()

        for result in results:
            tx_id = result["transaction_id"]
            cache_key = f"analysis:{tx_id}"

            import json

            cache.setex(cache_key, 86400, json.dumps(result["result"]))

        logger.info(f"Stored {len(results)} batch results")
    except Exception as e:
        logger.error(f"Failed to store batch results: {str(e)}")
