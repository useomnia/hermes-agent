"""Caller identity for requests to the paired Toolbox."""

from __future__ import annotations

import os

from tools.private_run import target_headers

BRAND_HEADER = "X-Omnio-Brand"


def startup_brand(default: str = "__default__") -> str:
    """The Brand this process was configured with at launch."""
    return (
        os.environ.get("OMNIO_TOOLBOX_BRAND", "").strip()
        or os.environ.get("OMNIO_BRAND_ID", "").strip()
        or default
    )


def toolbox_identity_headers(url: str, *, brand: str | None = None) -> dict[str, str]:
    """The startup Brand, or only the run reference under a run binding.

    Raises ``ValueError`` when a bound run targets a non-loopback endpoint.
    """
    return target_headers(url, {BRAND_HEADER: brand or startup_brand()})
