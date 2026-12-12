"""Prepare or execute the impulse subgroup in a fresh reproduction output."""
from study import HERE
import impulses


def main():
    if not (HERE/'run-01/impulse-plan.json').exists():
        impulses.prepare()
    else:
        impulses.run()
