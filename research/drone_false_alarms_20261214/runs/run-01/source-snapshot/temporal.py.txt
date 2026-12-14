"""Research-only causal confirmation; scores are never modified."""
from collections import deque


class Confirmation:
    def __init__(self, threshold, rule="single", offset=0.0):
        if rule not in ("single", "2_consecutive", "3_consecutive", "2_of_3"):
            raise ValueError("Unknown rule")
        if not 0 <= threshold <= 1 or not 0 <= offset <= 1:
            raise ValueError("Invalid thresholds")
        self.threshold, self.rule, self.offset = threshold, rule, offset
        self.reset()

    def reset(self):
        self.history = deque(maxlen=3)
        self.active = False
        self.context = None
        self.last_start = None

    def update(self, score, start, context, gap=False):
        """Context contains capture, source, model, generation and epoch identities."""
        if gap or context != self.context:
            self.reset()
            self.context = context
        if self.last_start is not None:
            if start <= self.last_start + 1e-8:
                return None
            if abs(start - self.last_start - .5) > 1e-8:
                self.reset()
                self.context = context
        self.last_start = start
        if self.offset and self.active:
            if score >= max(0., self.threshold - self.offset):
                return True
            self.active = False
            self.history.clear()
            return False
        self.history.append(score >= self.threshold)
        need = {"single": 1, "2_consecutive": 2, "3_consecutive": 3, "2_of_3": 3}[self.rule]
        history = list(self.history)[-need:]
        required = 2 if self.rule == "2_of_3" else need
        result = len(history) == need and sum(history) >= required
        self.active = result
        return result


def decisions(rows, scores, threshold, rule="single", offset=0.):
    state = Confirmation(threshold, rule, offset)
    result = []
    for row, score in zip(rows, scores):
        context = (row["recording_id"], row["interval_id"])
        result.append(state.update(float(score), row["start"], context))
    return result
