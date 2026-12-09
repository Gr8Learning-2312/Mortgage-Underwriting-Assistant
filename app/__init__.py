"""Mortgage underwriting multi-agent system."""

import os

# Opt out of the a2a-sdk legacy tracing hook (deprecated; it only emits a warning) and Chroma telemetry.
os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
