from __future__ import annotations


def require(package: str, extra_hint: str):
    try:
        return __import__(package)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            f"Optional package '{package}' is required here. Install with: {extra_hint}"
        ) from exc
