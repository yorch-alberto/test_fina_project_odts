
class TransferDetector:

    def __init__(
        self,
        confirmation_seconds=0.25,
        max_gap_seconds=0.8
    ):
        self.confirmation_seconds = confirmation_seconds
        self.max_gap_seconds = max_gap_seconds

        self.holders = {}
        self.candidates = {}
        self.last_seen = {}
        self.events = []

    def update(
        self,
        object_id,
        person_id,
        status,
        timestamp
    ):
        previous_seen = self.last_seen.get(object_id)

        if (
            previous_seen is not None
            and timestamp - previous_seen
            > self.max_gap_seconds
        ):
            self.holders.pop(object_id, None)
            self.candidates.pop(object_id, None)

        if status in ("unknown", "ambiguous"):
            self.candidates.pop(object_id, None)
            return None

        self.last_seen[object_id] = timestamp

        current_holder = self.holders.get(object_id)

        if person_id == current_holder:
            self.candidates.pop(object_id, None)
            return None

        candidate = self.candidates.get(object_id)

        if candidate is None or candidate[0] != person_id:
            self.candidates[object_id] = (
                person_id,
                timestamp
            )
            return None

        candidate_id, start_time = candidate

        if (
            timestamp - start_time
            < self.confirmation_seconds
        ):
            return None

        self.holders[object_id] = person_id
        self.candidates.pop(object_id, None)

        if current_holder is None:
            event_type = "acquisition"
        elif person_id is None:
            event_type = "release"
        else:
            event_type = "transfer"

        event = {
            "object_id": object_id,
            "event_type": event_type,
            "from_person": current_holder,
            "to_person": person_id,
            "timestamp": round(start_time, 3),
            "confirmed_at": round(timestamp, 3)
        }

        self.events.append(event)

        return event
