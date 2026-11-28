"""
Security and Cryptography Module.
Implements NIST-compliant password hashing using PBKDF2-HMAC-SHA256,
cryptographically secure per-user salt generation, and constant-time comparison.
"""
import hashlib
import secrets
from typing import Tuple


def generate_salt(length: int = 16) -> str:
    """Generates a cryptographically strong random salt string."""
    return secrets.token_hex(length)


def hash_password(password: str, salt: str = None, iterations: int = 100_000) -> Tuple[str, str]:
    """
    Hashes a plaintext password using PBKDF2-HMAC with SHA-256.

    Parameters:
        password: Raw user password string.
        salt: Optional existing hex salt. If None, a new random salt is generated.
        iterations: Number of hashing rounds (default 100,000 for NIST compliance).

    Returns:
        Tuple[str, str]: (derived_key_hex, salt_hex)
    """
    if not password or not isinstance(password, str):
        raise ValueError("Password must be a non-empty string.")

    if salt is None:
        salt = generate_salt(16)

    derived_key = hashlib.pbkdf2_hmac(
        hash_name="sha256",
        password=password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        iterations=iterations
    )
    return derived_key.hex(), salt


def verify_password(provided_password: str, stored_hash: str, salt: str, iterations: int = 100_000) -> bool:
    """
    Verifies a provided plaintext password against the stored hash and salt.
    Uses constant-time comparison (secrets.compare_digest) to prevent timing attacks.
    """
    if not provided_password or not stored_hash or not salt:
        return False

    computed_hash, _ = hash_password(provided_password, salt=salt, iterations=iterations)
    return secrets.compare_digest(computed_hash, stored_hash)
