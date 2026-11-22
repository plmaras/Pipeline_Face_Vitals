"""ROI polygons as MediaPipe Face Mesh landmark indices. Edit ROIs here only.

Stage: 4 (regions). Constraints: C2, C6, C7, R3.

Naming: "left"/"right" are the SUBJECT's left/right (anatomical). In a
non-mirrored video the subject's left cheek appears on the image's right side.

Polygons (each a closed loop of landmark indices, in order):

* forehead: band in the middle of the forehead, between the hairline points
  (109, 10, 338) and the line just above the eyebrows (69, 108, 151, 337, 299).
  Eyebrows are excluded because hair carries no pulse.
* left/right cheek: below the lower orbit (117/118 and mirrors) down to the
  level of the nostrils, lateral to the nose.
* left/right periocular: the strip *between* the lower eyelid region and the
  cheek. Built from MediaPipe's own eye contours "EyeLower2" (just below the
  eyelid ring) and "EyeLower3" (one ring further down), so the eye itself,
  eyelashes and blinks are excluded. The competition names periocular regions
  as fallback ROIs when the lower face is masked (C7).

Mirror pairs used (right <-> left): 116-345, 117-346, 118-347, 101-330,
36-266, 205-425, 187-411, 147-376, 123-352.
"""

from __future__ import annotations

ROI_POLYGONS: dict[str, tuple[int, ...]] = {
    "forehead": (109, 10, 338, 297, 299, 337, 151, 108, 69, 67),
    "right_cheek": (116, 117, 118, 101, 36, 205, 187, 147, 123),
    "left_cheek": (345, 346, 347, 330, 266, 425, 411, 376, 352),
    # EyeLower2 (left to right along the eye) then EyeLower3 reversed.
    "right_periocular": (
        226, 31, 228, 229, 230, 231, 232, 233, 244,
        245, 128, 121, 120, 119, 118, 117, 111, 143,
    ),
    "left_periocular": (
        464, 453, 452, 451, 450, 449, 448, 261, 446,
        372, 340, 346, 347, 348, 349, 350, 357, 465,
    ),
}  # fmt: skip

# Short codes for the compact "rois" field of output records, e.g. "F+LC+RC".
ROI_SHORT_NAMES: dict[str, str] = {
    "forehead": "F",
    "left_cheek": "LC",
    "right_cheek": "RC",
    "left_periocular": "LP",
    "right_periocular": "RP",
    "combined": "ALL",
}
