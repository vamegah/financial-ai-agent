"""
Authentication middleware for TRACE API.
"""

import json
from datetime import datetime, timedelta, timezone
import logging
import secrets
from typing import Any, Dict, List, Optional

import jwt
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.params import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from src.core.dependencies import get_cache
from config.settings import settings

logger = logging.getLogger(__name__)

security = HTTPBearer()


class AuthMiddleware(BaseHTTPMiddleware):
    """Authentication middleware for API requests"""

    def __init__(self, app: ASGIApp, **kwargs):
        super().__init__(app, **kwargs)
        self.secret_key = (
            settings.SECRET_KEY
            if hasattr(settings, "SECRET_KEY")
            else "development-secret-key-change-in-production"
        )
        self.algorithm = "HS256"
        self.token_cache_prefix = "auth_token:"
        self.api_key_cache_prefix = "api_key:"

        # In production, these would be in a database
        self.valid_api_keys = {
            "trace-api-key-1": {"roles": ["admin", "analyst"], "rate_limit": 1000},
            "trace-api-key-2": {"roles": ["analyst"], "rate_limit": 500},
            "trace-api-key-3": {"roles": ["viewer"], "rate_limit": 100},
        }

    async def dispatch(self, request: Request, call_next):
        """Process incoming request"""

        # Skip auth for health/docs/static and preflight
        if request.method.upper() == "OPTIONS":
            return await call_next(request)

        public_paths = {
            "/",
            "/health",
            "/docs",
            "/redoc",
            "/openapi.json",
            "/favicon.ico",
            "/flutter_service_worker.js",
        }
        if request.url.path in public_paths:
            return await call_next(request)

        try:
            # Get authorization header
            auth_header = request.headers.get("Authorization")

            if not auth_header:
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Missing authorization header"},
                )

            # Check rate limiting
            await self._check_rate_limit(request)

            # Validate token or API key
            user_info = await self._validate_auth(auth_header)

            # Add user info to request state
            request.state.user = user_info

            # Process request
            response = await call_next(request)

            # Add security headers
            response = self._add_security_headers(response)

            return response

        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
            )
        except Exception as e:
            logger.error(f"Authentication error: {str(e)}")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Authentication failed"},
            )

    async def _validate_auth(self, auth_header: str) -> Dict[str, Any]:
        """Validate authentication token or API key"""

        # Check if it's a Bearer token
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]

            # Check cache first
            cache = get_cache()
            cache_key = f"{self.token_cache_prefix}{token}"
            cached_user = cache.get(cache_key)

            if cached_user:
                import json

                return json.loads(cached_user)

            # Validate JWT token
            try:
                payload = jwt.decode(
                    token, self.secret_key, algorithms=[self.algorithm]
                )

                user_info = {
                    "user_id": payload.get("sub"),
                    "roles": payload.get("roles", []),
                    "permissions": payload.get("permissions", []),
                    "token_type": "jwt",
                }

                # Cache user info
                cache.setex(cache_key, 300, json.dumps(user_info))  # 5 minutes

                return user_info

            except jwt.ExpiredSignatureError:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired"
                )
            except jwt.InvalidTokenError:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token"
                )

        # Check if it's an API key
        elif auth_header.startswith("ApiKey "):
            api_key = auth_header[7:]

            # Check cache
            cache = get_cache()
            cache_key = f"{self.api_key_cache_prefix}{api_key}"
            cached_info = cache.get(cache_key)

            if cached_info:
                import json

                return json.loads(cached_info)

            # Validate API key
            if api_key in self.valid_api_keys:
                key_info = self.valid_api_keys[api_key]

                user_info = {
                    "api_key": api_key,
                    "roles": key_info["roles"],
                    "rate_limit": key_info["rate_limit"],
                    "token_type": "api_key",
                }

                # Cache API key info
                cache.setex(cache_key, 3600, json.dumps(user_info))  # 1 hour

                return user_info
            else:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key"
                )

        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authorization format",
            )

    async def _check_rate_limit(self, request: Request):
        """Check rate limiting for API key"""

        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return

        # Extract API key or user identifier
        identifier = self._extract_identifier(auth_header)

        if not identifier:
            return

        cache = get_cache()
        rate_key = (
            f"rate_limit:{identifier}:{datetime.now(timezone.utc).strftime('%Y%m%d%H')}"
        )

        # Get current count
        current_count = cache.get(rate_key)
        if not current_count:
            current_count = 0
        else:
            current_count = int(current_count)

        # Get rate limit for identifier
        limit = await self._get_rate_limit(identifier)

        if current_count >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Limit: {limit} requests per hour",
            )

        # Increment count
        cache.incr(rate_key)
        cache.expire(rate_key, 3600)  # 1 hour TTL

    def _extract_identifier(self, auth_header: str) -> Optional[str]:
        """Extract identifier from auth header"""

        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            try:
                # Extract user ID from token without validation
                # (this is just for rate limiting)
                import jwt

                payload = jwt.decode(token, options={"verify_signature": False})
                return payload.get("sub")
            except:
                return None

        elif auth_header.startswith("ApiKey "):
            return auth_header[7:]

        return None

    async def _get_rate_limit(self, identifier: str) -> int:
        """Get rate limit for identifier"""

        # Check cache for API key info
        cache = get_cache()
        cache_key = f"{self.api_key_cache_prefix}{identifier}"
        cached_info = cache.get(cache_key)

        if cached_info:
            import json

            info = json.loads(cached_info)
            return info.get("rate_limit", 100)

        # Default rate limit
        return 100

    def _add_security_headers(self, response):
        """Add security headers to response"""

        headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "X-XSS-Protection": "1; mode=block",
            "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
            "Content-Security-Policy": "default-src 'self'",
            "Referrer-Policy": "strict-origin-when-cross-origin",
        }

        for header, value in headers.items():
            response.headers[header] = value

        return response


# Helper functions for dependency injection


async def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API key from dependency"""

    auth_middleware = AuthMiddleware()

    try:
        user_info = await auth_middleware._validate_auth(
            f"{credentials.scheme} {credentials.credentials}"
        )
        return user_info
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))


def require_role(required_roles: List[str]):
    """Dependency to require specific roles"""

    async def role_checker(user: Dict[str, Any] = Depends(verify_api_key)):
        user_roles = user.get("roles", [])

        # Check if user has any of the required roles
        if not any(role in user_roles for role in required_roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions"
            )

        return user

    return role_checker


def require_permission(required_permission: str):
    """Dependency to require specific permission"""

    async def permission_checker(user: Dict[str, Any] = Depends(verify_api_key)):
        user_permissions = user.get("permissions", [])

        if required_permission not in user_permissions:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Missing permission: {required_permission}",
            )

        return user

    return permission_checker


# Token generation utilities


def create_access_token(
    user_id: str,
    roles: List[str],
    permissions: List[str],
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create JWT access token"""

    auth = AuthMiddleware()

    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(hours=1)

    payload = {
        "sub": user_id,
        "roles": roles,
        "permissions": permissions,
        "exp": expire,
        "iat": datetime.now(timezone.utc),
        "type": "access",
    }

    token = jwt.encode(payload, auth.secret_key, algorithm=auth.algorithm)

    return token


def create_api_key(
    roles: List[str], rate_limit: int = 1000, description: str = ""
) -> Dict[str, Any]:
    """Create new API key"""

    # Generate secure API key
    api_key = f"trace_{secrets.token_urlsafe(32)}"

    # Store API key info (in production, would be in database)
    key_info = {
        "api_key": api_key,
        "roles": roles,
        "rate_limit": rate_limit,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "active": True,
    }

    # Cache API key info
    cache = get_cache()
    cache_key = f"{AuthMiddleware().api_key_cache_prefix}{api_key}"
    cache.setex(cache_key, 86400, json.dumps(key_info))  # 24 hours

    return {"api_key": api_key, "key_info": key_info}
