"""
Security utilities for TRACE system.
"""

import hashlib
import hmac
import base64
import secrets
import string
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
import json
import logging
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
import jwt

logger = logging.getLogger(__name__)


class EncryptionManager:
    """Manager for data encryption and decryption"""

    def __init__(self, secret_key: Optional[str] = None, salt: Optional[bytes] = None):
        self.secret_key = secret_key or "default-secret-key-change-in-production"
        self.salt = salt or b"default-salt-change-in-production"

        # Derive encryption key
        self.fernet_key = self._derive_key(self.secret_key, self.salt)
        self.cipher = Fernet(self.fernet_key)

    def _derive_key(self, password: str, salt: bytes) -> bytes:
        """Derive encryption key from password and salt"""
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
        return key

    def encrypt_data(self, data: Any) -> str:
        """Encrypt data"""
        try:
            if isinstance(data, dict) or isinstance(data, list):
                data_str = json.dumps(data)
            else:
                data_str = str(data)

            encrypted = self.cipher.encrypt(data_str.encode())
            return encrypted.decode()
        except Exception as e:
            logger.error(f"Encryption failed: {str(e)}")
            raise

    def decrypt_data(self, encrypted_data: str) -> Any:
        """Decrypt data"""
        try:
            decrypted = self.cipher.decrypt(encrypted_data.encode())
            decrypted_str = decrypted.decode()

            # Try to parse as JSON
            try:
                return json.loads(decrypted_str)
            except json.JSONDecodeError:
                return decrypted_str
        except Exception as e:
            logger.error(f"Decryption failed: {str(e)}")
            raise

    def encrypt_sensitive_field(self, field_name: str, value: Any) -> Dict[str, str]:
        """Encrypt sensitive field with metadata"""
        encrypted = self.encrypt_data(value)

        return {
            "field": field_name,
            "encrypted_value": encrypted,
            "encryption_type": "fernet",
            "timestamp": datetime.utcnow().isoformat(),
        }

    def decrypt_sensitive_field(self, encrypted_field: Dict[str, Any]) -> Any:
        """Decrypt sensitive field"""
        if encrypted_field.get("encryption_type") != "fernet":
            raise ValueError(
                f"Unsupported encryption type: {encrypted_field.get('encryption_type')}"
            )

        return self.decrypt_data(encrypted_field["encrypted_value"])


class DataMasker:
    """Utility for masking sensitive data"""

    @staticmethod
    def mask_credit_card(number: str, mask_char: str = "*") -> str:
        """Mask credit card number"""
        if len(number) < 12:
            return number

        # Keep first 6 and last 4 digits visible
        visible_start = number[:6]
        visible_end = number[-4:]
        mask_length = len(number) - 10

        return f"{visible_start}{mask_char * mask_length}{visible_end}"

    @staticmethod
    def mask_email(email: str, mask_char: str = "*") -> str:
        """Mask email address"""
        if "@" not in email:
            return email

        local_part, domain = email.split("@", 1)

        if len(local_part) <= 2:
            masked_local = local_part[0] + mask_char
        else:
            masked_local = (
                local_part[0] + mask_char * (len(local_part) - 2) + local_part[-1]
            )

        # Mask domain partially
        domain_parts = domain.split(".")
        if len(domain_parts) >= 2:
            masked_domain = domain_parts[0][0] + mask_char * (len(domain_parts[0]) - 1)
            for part in domain_parts[1:]:
                masked_domain += f".{part}"
        else:
            masked_domain = domain

        return f"{masked_local}@{masked_domain}"

    @staticmethod
    def mask_phone(phone: str, mask_char: str = "*") -> str:
        """Mask phone number"""
        # Remove non-digit characters
        digits = "".join(filter(str.isdigit, phone))

        if len(digits) < 7:
            return phone

        # Keep country code and last 4 digits
        if len(digits) > 10:
            country_code = digits[:-10]
            local_number = digits[-10:]
        else:
            country_code = ""
            local_number = digits

        # Mask middle digits
        masked_local = (
            local_number[:3] + mask_char * (len(local_number) - 7) + local_number[-4:]
        )

        if country_code:
            return f"+{country_code} {masked_local}"
        else:
            return masked_local

    @staticmethod
    def mask_ssn(ssn: str, mask_char: str = "*") -> str:
        """Mask Social Security Number"""
        # Remove non-digit characters
        digits = "".join(filter(str.isdigit, ssn))

        if len(digits) != 9:
            return ssn

        return f"{mask_char * 3}-{mask_char * 2}-{digits[-4:]}"

    @staticmethod
    def mask_name(name: str, mask_char: str = "*") -> str:
        """Mask person name"""
        parts = name.split()

        if len(parts) == 0:
            return name

        masked_parts = []
        for part in parts:
            if len(part) <= 2:
                masked_parts.append(part[0] + mask_char)
            else:
                masked_parts.append(part[0] + mask_char * (len(part) - 2) + part[-1])

        return " ".join(masked_parts)

    @staticmethod
    def mask_address(address: str, mask_char: str = "*") -> str:
        """Mask address"""
        # Simple masking - just show city and zip
        parts = address.split(",")

        if len(parts) >= 2:
            city_state_zip = parts[-1].strip()
            return f"{mask_char * 10}, {city_state_zip}"
        else:
            return mask_char * len(address)


class TokenManager:
    """Manager for authentication tokens"""

    def __init__(self, secret_key: str, algorithm: str = "HS256"):
        self.secret_key = secret_key
        self.algorithm = algorithm

    def generate_access_token(
        self, user_id: str, roles: list, permissions: list, expires_hours: int = 1
    ) -> str:
        """Generate JWT access token"""

        payload = {
            "sub": user_id,
            "roles": roles,
            "permissions": permissions,
            "exp": datetime.utcnow() + timedelta(hours=expires_hours),
            "iat": datetime.utcnow(),
            "type": "access",
        }

        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)

    def generate_refresh_token(self, user_id: str, expires_days: int = 7) -> str:
        """Generate JWT refresh token"""

        payload = {
            "sub": user_id,
            "exp": datetime.utcnow() + timedelta(days=expires_days),
            "iat": datetime.utcnow(),
            "type": "refresh",
        }

        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)

    def validate_token(self, token: str) -> Dict[str, Any]:
        """Validate and decode JWT token"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            return payload
        except jwt.ExpiredSignatureError:
            raise ValueError("Token has expired")
        except jwt.InvalidTokenError:
            raise ValueError("Invalid token")

    def refresh_access_token(self, refresh_token: str) -> str:
        """Generate new access token from refresh token"""
        try:
            payload = self.validate_token(refresh_token)

            if payload.get("type") != "refresh":
                raise ValueError("Not a refresh token")

            # Generate new access token
            user_id = payload.get("sub")

            # In production, would fetch roles/permissions from database
            roles = payload.get("roles", [])
            permissions = payload.get("permissions", [])

            return self.generate_access_token(user_id, roles, permissions)

        except Exception as e:
            logger.error(f"Token refresh failed: {str(e)}")
            raise


class HashManager:
    """Manager for cryptographic hashing"""

    @staticmethod
    def hash_sensitive_data(data: str, salt: Optional[str] = None) -> str:
        """Hash sensitive data with optional salt"""
        if salt:
            data_to_hash = data + salt
        else:
            data_to_hash = data

        return hashlib.sha256(data_to_hash.encode()).hexdigest()

    @staticmethod
    def hmac_hash(data: str, key: str) -> str:
        """Generate HMAC hash"""
        return hmac.new(key.encode(), data.encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def generate_salt(length: int = 32) -> str:
        """Generate cryptographic salt"""
        return secrets.token_hex(length)

    @staticmethod
    def verify_hash(data: str, hash_value: str, salt: Optional[str] = None) -> bool:
        """Verify data against hash"""
        if salt:
            data_to_hash = data + salt
        else:
            data_to_hash = data

        calculated_hash = hashlib.sha256(data_to_hash.encode()).hexdigest()
        return hmac.compare_digest(calculated_hash, hash_value)


class SecureRandom:
    """Secure random value generation"""

    @staticmethod
    def generate_api_key(length: int = 32) -> str:
        """Generate secure API key"""
        alphabet = string.ascii_letters + string.digits + "-_"
        return "".join(secrets.choice(alphabet) for _ in range(length))

    @staticmethod
    def generate_password(length: int = 16) -> str:
        """Generate secure password"""
        alphabet = string.ascii_letters + string.digits + "!@#$%^&*"
        return "".join(secrets.choice(alphabet) for _ in range(length))

    @staticmethod
    def generate_session_id() -> str:
        """Generate session ID"""
        return secrets.token_urlsafe(32)

    @staticmethod
    def generate_secure_random_int(min_val: int, max_val: int) -> int:
        """Generate secure random integer"""
        return secrets.randbelow(max_val - min_val + 1) + min_val


class SecurityAuditor:
    """Security audit utilities"""

    def __init__(self, logger_name: str = "security"):
        self.logger = logging.getLogger(logger_name)

    def log_security_event(
        self,
        event_type: str,
        severity: str,
        user_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        resource: Optional[str] = None,
    ):
        """Log security event"""

        event_data = {
            "event_type": event_type,
            "severity": severity,
            "timestamp": datetime.utcnow().isoformat(),
            "user_id": user_id,
            "ip_address": ip_address,
            "resource": resource,
            "details": details or {},
        }

        if severity == "critical":
            self.logger.critical("Security Event", extra={"security_event": event_data})
        elif severity == "high":
            self.logger.error("Security Event", extra={"security_event": event_data})
        elif severity == "medium":
            self.logger.warning("Security Event", extra={"security_event": event_data})
        else:
            self.logger.info("Security Event", extra={"security_event": event_data})

    def detect_brute_force(
        self, user_id: str, failed_attempts: int, time_window_minutes: int = 5
    ) -> bool:
        """Detect brute force attack"""

        threshold = 5  # Failed attempts threshold

        if failed_attempts >= threshold:
            self.log_security_event(
                event_type="brute_force_detected",
                severity="high",
                user_id=user_id,
                details={
                    "failed_attempts": failed_attempts,
                    "time_window_minutes": time_window_minutes,
                    "threshold": threshold,
                },
            )
            return True

        return False

    def detect_unauthorized_access(
        self, user_id: str, resource: str, required_roles: list, user_roles: list
    ):
        """Detect unauthorized access attempt"""

        if not any(role in user_roles for role in required_roles):
            self.log_security_event(
                event_type="unauthorized_access",
                severity="medium",
                user_id=user_id,
                resource=resource,
                details={"required_roles": required_roles, "user_roles": user_roles},
            )
            return True

        return False

    def detect_data_exfiltration(
        self, user_id: str, data_size: int, resource: str, threshold_mb: int = 100
    ):
        """Detect potential data exfiltration"""

        threshold_bytes = threshold_mb * 1024 * 1024

        if data_size > threshold_bytes:
            self.log_security_event(
                event_type="data_exfiltration_suspected",
                severity="high",
                user_id=user_id,
                resource=resource,
                details={
                    "data_size_bytes": data_size,
                    "data_size_mb": data_size / (1024 * 1024),
                    "threshold_mb": threshold_mb,
                },
            )
            return True

        return False


# Global instances for convenience
encryption_manager = EncryptionManager()
data_masker = DataMasker()
token_manager = TokenManager(secret_key="your-secret-key-change-in-production")
hash_manager = HashManager()
secure_random = SecureRandom()
security_auditor = SecurityAuditor()


# Convenience functions
def encrypt_data(data: Any) -> str:
    """Encrypt data using global encryption manager"""
    return encryption_manager.encrypt_data(data)


def decrypt_data(encrypted_data: str) -> Any:
    """Decrypt data using global encryption manager"""
    return encryption_manager.decrypt_data(encrypted_data)


def hash_sensitive_data(data: str, salt: Optional[str] = None) -> str:
    """Hash sensitive data"""
    return hash_manager.hash_sensitive_data(data, salt)


def generate_secure_token() -> str:
    """Generate secure random token"""
    return secure_random.generate_session_id()


def validate_token(token: str) -> Dict[str, Any]:
    """Validate JWT token"""
    return token_manager.validate_token(token)


def verify_api_key(api_key: str = None) -> str:
    """
    Verify API key for request authentication.
    Can be used as a FastAPI dependency.

    In production, this would validate against a database of valid keys.
    For now, it accepts any non-empty key and logs the access.
    """
    if not api_key:
        from fastapi import HTTPException, status

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key is missing",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # In production, validate the API key against a database
    # For now, just return the key if provided
    logger.info(f"API key verified for access")
    return api_key


def require_role(required_roles: Optional[list] = None):
    """
    Create a dependency function to verify user has required role.
    Can be used with Depends() in FastAPI route handlers.

    Args:
        required_roles: List of role strings that are permitted (e.g., ["admin", "auditor"])

    Returns:
        A dependency function for use with FastAPI Depends()

    Usage:
        @app.get("/admin")
        async def admin_route(user = Depends(require_role(["admin"]))):
            ...
    """
    if required_roles is None:
        required_roles = []

    def check_role(token: str = None) -> Dict[str, Any]:
        """Inner dependency function to check role"""
        if not token:
            from fastapi import HTTPException, status

            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token is missing",
                headers={"WWW-Authenticate": "Bearer"},
            )

        try:
            payload = validate_token(token)
            user_roles = payload.get("roles", [])

            # Check if user has any of the required roles
            if required_roles and not any(
                role in user_roles for role in required_roles
            ):
                from fastapi import HTTPException, status

                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"User does not have required roles: {required_roles}",
                )

            return payload
        except ValueError as e:
            from fastapi import HTTPException, status

            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(e),
                headers={"WWW-Authenticate": "Bearer"},
            )

    return check_role
