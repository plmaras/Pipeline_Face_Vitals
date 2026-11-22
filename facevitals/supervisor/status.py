"""Status flags for output records.

Stage: 9 (supervisor). Constraint: C7 (never fail silently).

Rules (pass 1):
    * No target locked (SEARCHING or LOST)      -> TARGET_LOST, no HR.
    * Target locked but no usable signal        -> NO_SIGNAL, no HR.
    * A lower-face ROI (cheeks) is unusable while
      another ROI is usable                     -> MASKED_PARTIAL (HR may still be given).
    * HR given and nothing else to report       -> OK.
"""

from __future__ import annotations

from facevitals.core.types import StatusFlag


def window_flags(
    hr_available: bool,
    kept_rois: set[str],
    lower_face_rois: tuple[str, ...],
    configured_rois: tuple[str, ...],
) -> tuple[StatusFlag, ...]:
    flags: list[StatusFlag] = []
    lower_configured = [r for r in lower_face_rois if r in configured_rois]
    if kept_rois and any(r not in kept_rois for r in lower_configured):
        flags.append(StatusFlag.MASKED_PARTIAL)
    if not hr_available:
        flags.insert(0, StatusFlag.NO_SIGNAL)
    if not flags:
        flags.append(StatusFlag.OK)
    return tuple(flags)
