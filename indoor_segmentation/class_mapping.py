"""
Mapping from ADE20K 150-class indices to user-defined labels.

ADE20K class list reference:
  https://github.com/CSAILVision/sceneparsing/blob/master/objectInfo150.csv

The OneFormer model outputs class indices 0-149 (0-based).
We collapse them into 22 user labels.
"""

from typing import Dict

# ── User label IDs and names ──────────────────────────────────────────
USER_LABELS: Dict[int, str] = {
    0: "unlabeled",
    1: "wall",
    2: "floor",
    3: "ceiling",
    4: "column",
    5: "beam",
    6: "door",
    7: "window",
    8: "pipe",
    9: "duct",
    10: "conduit",
    11: "electrical_fixture",
    12: "table",
    13: "chair",
    14: "desk",
    15: "shelving",
    16: "cabinet",
    17: "light_fixture",
    18: "outlet",
    19: "switch",
    20: "person",
    21: "noise",
}

NUM_USER_CLASSES = len(USER_LABELS)

# Labels that should be removed (or flagged) in the final output
REMOVE_LABELS = {20, 21}  # person, noise

# ── ADE20K (0-based) → user label ID ─────────────────────────────────
# Only non-zero mappings are listed; everything else defaults to 0 (unlabeled).
_ADE20K_NONZERO: Dict[int, int] = {
    0: 1,    # wall
    3: 2,    # floor
    5: 3,    # ceiling
    8: 7,    # windowpane → window
    10: 16,  # cabinet
    12: 20,  # person
    14: 6,   # door
    15: 12,  # table
    19: 13,  # chair
    24: 15,  # shelf → shelving
    30: 13,  # armchair → chair
    33: 14,  # desk
    36: 17,  # lamp → light_fixture
    42: 4,   # column / pillar → column
    44: 16,  # chest of drawers → cabinet
    58: 6,   # screen door → door
    62: 15,  # bookcase → shelving
    64: 12,  # coffee table → table
    75: 13,  # swivel chair → chair
    82: 17,  # light → light_fixture
    85: 17,  # chandelier → light_fixture
    93: 4,   # pole → column
    110: 13, # stool → chair
    134: 17, # sconce → light_fixture
}

# Build the full 150-entry lookup table
ADE20K_TO_USER: Dict[int, int] = {i: _ADE20K_NONZERO.get(i, 0) for i in range(150)}

# ── Grounding-DINO text prompt → user label ID ───────────────────────
MEP_PROMPT_TO_LABEL: Dict[str, int] = {
    "pipe": 8,
    "duct": 9,
    "conduit": 10,
    "electrical outlet": 18,
    "light switch": 19,
    "cable tray": 10,     # treat cable tray as conduit
    "sprinkler head": 11, # electrical / fire fixture
}


def map_ade20k_labels(label_map):
    """Vectorised mapping of an ADE20K label map to user labels.

    Parameters
    ----------
    label_map : np.ndarray  [H, W], int – ADE20K class indices (0-149)

    Returns
    -------
    np.ndarray [H, W], uint8 – user label indices (0-21)
    """
    import numpy as np

    lut = np.zeros(150, dtype=np.uint8)
    for ade_id, user_id in ADE20K_TO_USER.items():
        lut[ade_id] = user_id
    return lut[label_map]
