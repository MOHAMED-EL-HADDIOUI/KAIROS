"""Streaming layer: windowed aggregation, burst detection, enrichment."""

from kairos.streaming.processor import StreamProcessor
from kairos.streaming.windows import BurstDetector, TumblingWindow

__all__ = ["StreamProcessor", "TumblingWindow", "BurstDetector"]
