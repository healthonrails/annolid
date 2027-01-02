from __future__ import annotations

TILE_NATIVE_CREATE_MODES = (
    "point",
    "line",
    "linestrip",
    "polygon",
    "rectangle",
    "oriented_rectangle",
    "circle",
    "circle_3p",
)

LARGE_IMAGE_DRAW_MODE_LABELS = {
    "polygon": "Polygon",
    "rectangle": "Rectangle",
    "oriented_rectangle": "Oriented Rectangle",
    "circle": "Circle",
    "circle_3p": "Circle (3-Point)",
    "point": "Point",
    "line": "Line",
    "linestrip": "Line Strip",
    "ai_polygon": "AI Polygon",
    "ai_mask": "AI Mask",
    "grounding_sam": "Grounding SAM",
    "polygonSAM": "Polygon SAM",
}


_DRAW_MODE_LABELS_LOWER = {
    k.lower(): v for k, v in LARGE_IMAGE_DRAW_MODE_LABELS.items()
}


def is_tile_native_create_mode(create_mode: str | None) -> bool:
    return str(create_mode or "").lower() in TILE_NATIVE_CREATE_MODES


def large_image_draw_mode_label(create_mode: str | None) -> str:
    mode = str(create_mode or "")
    return (
        LARGE_IMAGE_DRAW_MODE_LABELS.get(mode)
        or _DRAW_MODE_LABELS_LOWER.get(mode.lower())
        or mode
        or "editing"
    )
