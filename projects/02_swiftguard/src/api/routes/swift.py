"""
SWIFT message processing routes
"""

from fastapi import APIRouter, HTTPException, Query, Body, Depends
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from datetime import datetime

from src.parsers.swift_parser import SWIFTParser
from src.tools.message_formatter import MessageFormatter
from src.workflows.workflow_manager import WorkflowManager, WorkflowType

router = APIRouter()
parser = SWIFTParser()
workflow_manager = None  # Lazy init on first request


def get_workflow_manager() -> WorkflowManager:
    """Get workflow manager instance, initializing on first call"""
    global workflow_manager
    if workflow_manager is None:
        workflow_manager = WorkflowManager()
    return workflow_manager


class SWIFTMessageRequest(BaseModel):
    """Request model for SWIFT message processing"""

    raw_message: str
    message_type: Optional[str] = None
    priority: Optional[str] = "N"
    process_workflow: Optional[str] = "prompt_chaining"


class BatchProcessRequest(BaseModel):
    """Request model for batch processing"""

    messages: List[SWIFTMessageRequest]
    workflow_type: str = "orchestrator_workers"
    batch_size: Optional[int] = 10


@router.post("/parse")
async def parse_swift_message(request: SWIFTMessageRequest):
    """Parse a SWIFT message"""
    try:
        parse_result = parser.parse_message(request.raw_message)

        if parse_result.is_parsed:
            return {
                "success": True,
                "parsed_message": parse_result.message.dict(),
                "fields": [field.dict() for field in parse_result.fields],
                "parse_errors": parse_result.parse_errors,
            }
        else:
            raise HTTPException(
                status_code=400,
                detail={"success": False, "errors": parse_result.parse_errors},
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/process")
async def process_swift_message(request: SWIFTMessageRequest):
    """Process SWIFT message through workflow"""
    try:
        # First parse the message
        parse_result = parser.parse_message(request.raw_message)

        if not parse_result.is_parsed:
            raise HTTPException(
                status_code=400,
                detail={"success": False, "errors": parse_result.parse_errors},
            )

        # Execute workflow
        workflow_type = WorkflowType(request.process_workflow.lower())

        result = await get_workflow_manager().execute_workflow(
            workflow_type,
            {
                "swift_message": parse_result.message.dict(),
                "message_type": request.message_type
                or parse_result.message.message_type,
            },
        )

        if result.get("success", False):
            return result
        else:
            raise HTTPException(status_code=500, detail=result.get("error"))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch-process")
async def batch_process_messages(request: BatchProcessRequest):
    """Process multiple SWIFT messages in batch"""
    try:
        # Parse all messages
        parsed_messages = []
        parse_errors = []

        for i, msg_request in enumerate(request.messages):
            parse_result = parser.parse_message(msg_request.raw_message)

            if parse_result.is_parsed:
                parsed_messages.append(parse_result.message.dict())
            else:
                parse_errors.append({"index": i, "errors": parse_result.parse_errors})

        if not parsed_messages:
            raise HTTPException(
                status_code=400,
                detail={
                    "success": False,
                    "errors": "No messages could be parsed",
                    "parse_errors": parse_errors,
                },
            )

        # Execute batch workflow
        workflow_type = WorkflowType(request.workflow_type.lower())

        result = await get_workflow_manager().execute_workflow(
            workflow_type, {"swift_messages": parsed_messages[: request.batch_size]}
        )

        return {
            "success": True,
            "total_messages": len(request.messages),
            "successfully_parsed": len(parsed_messages),
            "parse_errors": parse_errors,
            "batch_size": min(request.batch_size, len(parsed_messages)),
            "workflow_result": result,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/template/{message_type}")
async def get_message_template(message_type: str):
    """Get SWIFT message template"""
    try:
        from src.tools.swift_tools import SWIFTTools

        if message_type == "103":
            template = SWIFTTools.generate_mt103_template()
            formatted = MessageFormatter.format_swift_message(template)

            return {
                "success": True,
                "message_type": "103",
                "template": formatted,
                "blocks": template,
                "description": "MT103 - Single Customer Credit Transfer",
            }
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Template for message type {message_type} not available",
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/format/prettify")
async def prettify_message(raw_message: str = Body(..., embed=True)):
    """Prettify SWIFT message for display"""
    try:
        pretty = MessageFormatter.prettify_swift_message(raw_message)

        return {"success": True, "original": raw_message, "prettified": pretty}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/validate/fields")
async def validate_field_lengths(raw_message: str = Body(..., embed=True)):
    """Validate SWIFT field lengths"""
    try:
        issues = MessageFormatter.validate_field_lengths(raw_message)

        return {
            "success": True,
            "total_issues": len(issues),
            "issues": issues,
            "is_valid": len(issues) == 0,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/extract/{field_tag}")
async def extract_field(
    field_tag: str,
    raw_message: str = Query(..., description="SWIFT message"),
):
    """Extract specific field from SWIFT message"""
    try:
        from src.parsers.field_extractor import FieldExtractor
        from src.parsers.swift_parser import SWIFTParser

        # Parse message
        parse_result = parser.parse_message(raw_message)

        if not parse_result.is_parsed:
            raise HTTPException(status_code=400, detail="Failed to parse SWIFT message")

        # Extract specific field
        extractor = FieldExtractor()
        transaction_data = extractor.extract_transaction_data(parse_result.fields)

        if field_tag in transaction_data:
            return {
                "success": True,
                "field": field_tag,
                "data": transaction_data[field_tag],
            }
        else:
            return {
                "success": False,
                "field": field_tag,
                "error": f"Field {field_tag} not found in message",
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/create/mt103")
async def create_mt103_message(transaction_data: Dict[str, Any]):
    """Create MT103 message from transaction data"""
    try:
        message = MessageFormatter.create_mt103(transaction_data)

        return {
            "success": True,
            "message": message,
            "message_type": "103",
            "transaction_data": transaction_data,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
