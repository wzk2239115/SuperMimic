"""Score the fixed live settling handoff under the original native standing criterion."""

import tyro
from probe_q1_stand_settling import make_factory

from supermimic.recovery_fall_eval import Config, evaluate_rows, run


def rows(cfg, indices, examples):
  return evaluate_rows(cfg, indices, examples, make_factory(settle=True))


if __name__ == "__main__":
  run(
    tyro.cli(Config),
    row_evaluator=rows,
    experiment={"controller": "policy_then_settle"},
  )
