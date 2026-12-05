"""sport-pose-metrics — markerless movement-quality assessment from video.

Extracts 3D body landmarks with MediaPipe, computes joint-angle signals,
detects repetitions, scores each repetition against a configurable rubric,
and writes a per-frame table, a per-rep table, an annotated video and a report.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
