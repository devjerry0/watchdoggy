from __future__ import annotations

import cv2

# Detection-overlay styling (OpenCV uses BGR). A white line under each colored
# one keeps the box visible on dark and on light kitchens.
_BOX_THICKNESS = 2
_EDGE_COLOR = (255, 255, 255)
_LABEL_FONT_SCALE = 0.45
_LABEL_PAD = 4
_DOG_ACTIVE_COLOR = (106, 0, 200)     # the dashboard's "dog" color: will trigger
_DOG_IGNORED_COLOR = (110, 110, 110)  # grey: outside the watch area, ignored
_PERSON_COLOR = (120, 82, 28)         # slate blue: shown, never alerted on
_INVENTORY_COLOR = (70, 82, 92)       # muted: things on the counter


def _draw_box(out, box, label, confidence, color, thickness=_BOX_THICKNESS):
    x1, y1, x2, y2 = box
    cv2.rectangle(out, (x1, y1), (x2, y2), _EDGE_COLOR, thickness + 2)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    text = f"{label} {confidence:.2f}"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, _LABEL_FONT_SCALE, 1)
    top = max(0, y1 - h - 2 * _LABEL_PAD)
    cv2.rectangle(out, (x1, top), (x1 + w + 2 * _LABEL_PAD, top + h + 2 * _LABEL_PAD),
                  color, cv2.FILLED)
    cv2.putText(out, text, (x1 + _LABEL_PAD, top + h + _LABEL_PAD),
                cv2.FONT_HERSHEY_SIMPLEX, _LABEL_FONT_SCALE, _EDGE_COLOR, 1, cv2.LINE_AA)


def annotate(frame, detections, in_zone=None, people=None, inventory=None):
    """The picture with its boxes. The watch area is not drawn here: the
    dashboard draws it over the picture when asked, and clips stay clean."""
    out = frame.copy()
    active = detections if in_zone is None else in_zone
    for i in inventory or []:
        _draw_box(out, i.box, i.label, i.confidence, _INVENTORY_COLOR, thickness=1)
    for p in people or []:
        _draw_box(out, p.box, p.label, p.confidence, _PERSON_COLOR)
    for d in detections:
        color = _DOG_ACTIVE_COLOR if d in active else _DOG_IGNORED_COLOR
        _draw_box(out, d.box, d.label, d.confidence, color)
    return out
