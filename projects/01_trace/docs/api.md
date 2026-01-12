# TRACE API Documentation

## Overview

TRACE (Transactional Risk Analysis & Compliance Engine) is a comprehensive system for analyzing financial transactions for risk and compliance using Large Language Models and agentic workflows.

## Base URL
```
https://api.trace.example.com/api/v1
```

## Authentication

All API endpoints require authentication. Use either:

1. **API Key**: `ApiKey <your-api-key>`
2. **JWT Token**: `Bearer <jwt-token>`

### Headers
```
Authorization: ApiKey trace_abc123...
Content-Type: application/json
```

## Rate Limiting

- Standard: 100 requests per hour
- Premium: 1000 requests per hour
- Enterprise: Custom limits

## API Endpoints

### Transactions

#### Analyze Single Transaction
```http
POST /transactions/analyze
```
Analyze a single transaction for risk and compliance.

**Request Body:**
```json
{
    "transaction_id": "TX_20240115_001",
    "type": "wire_transfer",
    "amount": 15000.00,
    "currency": "USD",
    "sender_id": "CUST_001",
    "sender_name": "John Smith",
    "sender_account": "US123456789",
    "sender_country": "US",
    "recipient_id": "CUST_002",
    "recipient_name": "Jane Doe",
    "recipient_account": "GB98MIDL07009312345678",
    "recipient_country": "GB",
    "description": "Payment for consulting services"
}
```

**Response:**
```json
{
    "transaction_id": "TX_20240115_001",
    "analysis_id": "wf_tx_20240115_001_123456789",
    "status": "completed",
    "result": {
        "risk_assessment": {
            "overall_risk_score": 0.42,
            "risk_level": "medium",
            "recommended_action": "review"
        },
        "final_decision": {
            "decision": "review",
            "confidence": 0.85
        },
        "regulatory_compliance": {
            "aml_compliant": true,
            "kyc_verified": true,
            "sanctions_cleared": true
        }
    },
    "timestamp": "2024-01-15T10:30:00Z"
}
```

#### Analyze Batch Transactions
```http
POST /transactions/analyze/batch
```
Analyze multiple transactions in batch.

**Request Body:**
```json
{
    "transactions": [
        { "transaction_id": "TX_001", "amount": 1000, ... },
        { "transaction_id": "TX_002", "amount": 5000, ... }
    ],
    "parallel": true,
    "max_workers": 4
}
```

**Response:**
```json
{
    "total": 2,
    "successful": 2,
    "failed": 0,
    "results": [
        {
            "transaction_id": "TX_001",
            "result": { ... }
        },
        {
            "transaction_id": "TX_002",
            "result": { ... }
        }
    ],
    "timestamp": "2024-01-15T10:31:00Z"
}
```

#### Get Transaction Analysis
```http
GET /transactions/{transaction_id}
```
Retrieve analysis results for a transaction.

**Parameters:**
- `include_details`: Include detailed analysis (optional, default: false)

**Response:**
```json
{
    "transaction_id": "TX_20240115_001",
    "status": "completed",
    "summary": {
        "risk_score": 0.42,
        "decision": "review",
        "timestamp": "2024-01-15T10:30:00Z"
    },
    "detailed_result": { ... }
}
```

#### Validate Transaction
```http
POST /transactions/validate
```
Validate a transaction without full analysis.

**Request Body:**
```json
{
    "transaction": { ... },
    "customer_data": {
        "customer_id": "CUST_001",
        "kyc_status": "verified",
        "risk_score": 0.3
    }
}
```

**Response:**
```json
{
    "transaction_id": "TX_20240115_001",
    "validation_result": {
        "data_validation": {
            "is_valid": true,
            "errors": []
        },
        "business_validation": {
            "is_valid": true,
            "warnings": ["High amount for customer tier"]
        },
        "overall_valid": true
    }
}
```

### Risk Assessment

#### Get Customer Risk Score
```http
GET /risk/score/{customer_id}
```
Get risk score for a customer.

**Parameters:**
- `include_history`: Include risk score history (optional)
- `recalculate`: Force recalculation (optional)

**Response:**
```json
{
    "customer_id": "CUST_001",
    "risk_data": {
        "risk_score": 0.35,
        "risk_category": "low",
        "kyc_status": "verified",
        "pep_status": false,
        "risk_factors": ["new_customer", "high_transaction_volume"]
    },
    "timestamp": "2024-01-15T10:32:00Z"
}
```

#### Assess Transaction Risk
```http
POST /risk/assess
```
Assess risk for a transaction.

**Request Body:**
```json
{
    "transaction": { ... },
    "use_ml": true
}
```

**Response:**
```json
{
    "transaction_id": "TX_20240115_001",
    "assessment": {
        "overall_risk_score": 0.65,
        "risk_level": "high",
        "recommended_action": "escalate",
        "indicators": [
            {
                "category": "fraud",
                "score": 0.7,
                "reason": "Unusual transaction pattern"
            }
        ]
    }
}
```

#### Screen Entity
```http
POST /risk/screen
```
Screen entity against watchlists.

**Request Body:**
```json
{
    "entity_data": {
        "name": "John Smith",
        "type": "individual",
        "country": "US"
    },
    "watchlists": ["ofac", "un", "eu"]
}
```

**Response:**
```json
{
    "entity": "John Smith",
    "screening_result": {
        "success": true,
        "matches": [],
        "match_count": 0,
        "is_cleared": true
    },
    "watchlists_checked": ["ofac", "un", "eu"]
}
```

#### Get Risk Trends
```http
GET /risk/trends
```
Get risk analysis trends.

**Parameters:**
- `timeframe`: 1d, 7d, 30d (optional, default: 7d)
- `risk_level`: Filter by risk level (optional)

**Response:**
```json
{
    "trends": {
        "timeframe": "7d",
        "total_assessments": 1250,
        "risk_distribution": {
            "low": 850,
            "medium": 300,
            "high": 90
        },
        "average_risk_score": 0.28,
        "trend": "stable"
    }
}
```

### Audit & Compliance

#### Get Audit Trail
```http
GET /audit/transactions
```
Get audit trail for transactions.

**Parameters:**
- `transaction_id`: Filter by transaction ID (optional)
- `customer_id`: Filter by customer ID (optional)
- `start_date`: Start date for filtering (optional)
- `end_date`: End date for filtering (optional)
- `limit`: Maximum number of results (optional, default: 100)
- `offset`: Pagination offset (optional, default: 0)

**Response:**
```json
{
    "total_count": 1250,
    "limit": 100,
    "offset": 0,
    "records": [
        {
            "audit_id": "AUDIT_001",
            "transaction_id": "TX_20240115_001",
            "event_type": "transaction_analysis",
            "user_id": "analyst_001",
            "timestamp": "2024-01-15T10:30:00Z",
            "status": "completed"
        }
    ]
}
```

#### Get Compliance Reports
```http
GET /audit/compliance
```
Get compliance reports.

**Parameters:**
- `report_type`: Type of compliance report (optional)
- `status`: Filter by compliance status (optional)
- `start_date`: Start date for filtering (optional)
- `end_date`: End date for filtering (optional)

**Response:**
```json
{
    "total_reports": 50,
    "reports": [
        {
            "report_id": "COMP_20240115_001",
            "transaction_id": "TX_20240115_001",
            "overall_status": "pass",
            "checks": [
                {
                    "regulation": "aml",
                    "status": "pass",
                    "requirements": ["Customer due diligence", "Transaction monitoring"]
                }
            ],
            "timestamp": "2024-01-15T10:30:00Z"
        }
    ]
}
```

#### Get Risk Alerts
```http
GET /audit/alerts
```
Get risk alerts.

**Parameters:**
- `alert_level`: Filter by alert level (optional)
- `resolved`: Filter by resolved status (optional)
- `start_date`: Start date for filtering (optional)
- `end_date`: End date for filtering (optional)

**Response:**
```json
{
    "alerts": [
        {
            "alert_id": "ALERT_20240115_001",
            "transaction_id": "TX_20240115_001",
            "alert_level": "high",
            "alert_type": "fraud",
            "description": "Suspicious transaction pattern detected",
            "created_at": "2024-01-15T10:30:00Z",
            "resolved": false
        }
    ]
}
```

#### Resolve Risk Alert
```http
POST /audit/alerts/{alert_id}/resolve
```
Resolve a risk alert.

**Request Body:**
```json
{
    "resolution_notes": "False positive - normal business transaction",
    "is_false_positive": true
}
```

**Response:**
```json
{
    "alert_id": "ALERT_20240115_001",
    "status": "resolved",
    "resolved_by": "analyst_001",
    "resolved_at": "2024-01-15T10:35:00Z"
}
```

## Error Handling

### Error Responses
All error responses follow this format:

```json
{
    "error": {
        "code": "VALIDATION_ERROR",
        "message": "Transaction validation failed",
        "details": {
            "field": "amount",
            "issue": "Amount must be positive"
        },
        "timestamp": "2024-01-15T10:30:00Z"
    }
}
```

### Common Error Codes

| Code | HTTP Status | Description |
|------|-------------|-------------|
| VALIDATION_ERROR | 400 | Input validation failed |
| AUTHENTICATION_ERROR | 401 | Authentication failed |
| AUTHORIZATION_ERROR | 403 | Insufficient permissions |
| NOT_FOUND | 404 | Resource not found |
| RATE_LIMIT_EXCEEDED | 429 | Rate limit exceeded |
| INTERNAL_ERROR | 500 | Internal server error |
| SERVICE_UNAVAILABLE | 503 | Service temporarily unavailable |

## Webhooks

TRACE supports webhooks for asynchronous notifications.

### Webhook Events
- `transaction.analyzed`: Transaction analysis completed
- `risk.alert.created`: New risk alert created
- `compliance.violation`: Compliance violation detected
- `workflow.completed`: Workflow execution completed

### Webhook Payload
```json
{
    "event": "transaction.analyzed",
    "data": {
        "transaction_id": "TX_20240115_001",
        "analysis_id": "wf_tx_20240115_001_123456789",
        "risk_score": 0.42,
        "decision": "review"
    },
    "timestamp": "2024-01-15T10:30:00Z"
}
```

## SDKs

### Python SDK
```python
from trace_sdk import TraceClient

client = TraceClient(api_key="your-api-key")

# Analyze transaction
result = client.analyze_transaction(transaction_data)

# Get risk score
risk_score = client.get_customer_risk_score("CUST_001")

# Screen entity
screening = client.screen_entity("John Smith", country="US")
```

### JavaScript SDK
```javascript
import { TraceClient } from '@trace/sdk';

const client = new TraceClient({ apiKey: 'your-api-key' });

// Analyze transaction
const result = await client.analyzeTransaction(transactionData);

// Get risk score
const riskScore = await client.getCustomerRiskScore('CUST_001');
```

## Rate Limits

| Plan | Requests/Hour | Burst Limit | Concurrent |
|------|---------------|-------------|------------|
| Free | 100 | 10 | 2 |
| Pro | 1,000 | 100 | 10 |
| Enterprise | Custom | Custom | Custom |

## Support

- **Email**: api-support@trace.example.com
- **Documentation**: https://docs.trace.example.com
- **Status**: https://status.trace.example.com

## Changelog

### v1.0.0 (2024-01-15)
- Initial release
- Transaction analysis endpoints
- Risk assessment endpoints
- Audit and compliance endpoints
- Webhook support
- Python and JavaScript SDKs
