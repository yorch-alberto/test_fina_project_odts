
import math


def point_to_box_distance(point, box):
    x, y = point
    x1, y1, x2, y2 = box

    dx = max(x1 - x, 0, x - x2)
    dy = max(y1 - y, 0, y - y2)

    return math.hypot(dx, dy)


def estimate_holder(
    object_box,
    people,
    max_distance=0.35,
    ambiguity_margin=0.025
):
    candidates = []

    for person_id, person in people.items():

        wrists = person["wrists"]

        if not wrists:
            continue

        x1, y1, x2, y2 = person["bbox"]

        person_height = max(y2 - y1, 1)

        distance = min(
            point_to_box_distance(wrist, object_box)
            for wrist in wrists
        )

        # Normalize by person size
        normalized_distance = distance / person_height

        candidates.append(
            (normalized_distance, person_id)
        )

    candidates.sort()

    if not candidates:
        return None, "unknown"

    best_distance, best_person = candidates[0]

    if best_distance > max_distance:
        return None, "unheld"

    # Both people are close to the object
    if len(candidates) > 1:
        second_distance = candidates[1][0]

        if (
            second_distance <= max_distance
            and second_distance - best_distance
            < ambiguity_margin
        ):
            return None, "ambiguous"

    return best_person, "held"
