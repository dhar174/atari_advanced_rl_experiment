# Repository agent instructions

## Preserve and repair the existing design

The [feature-preservation rule](README.md#feature-preservation) is a strict
constraint for all work in this repository. The goal is to make the original
intended design work, including dormant and broken capabilities and modes.

- Before making a repair, use the [feature inventory](docs/feature-inventory.md)
  and the [original notebook](AtariCNN_EX.ipynb) to identify the behavior to
  preserve. Keep the notebook unchanged as the source record.
- Fix incorrect behavior and refactor implementation as needed. Do not remove,
  silently disable, or mark an existing capability unsupported to pass a test,
  simplify a port, or fit a resource budget.
- Verify each affected mode at its intended interface. Test mutually exclusive
  modes separately. If an existing mode still cannot run, report the blocker
  and the missing evidence.
- Keep the [pinned Assault feedforward reference](README.md#run-the-assault-reference)
  reproducible. Label stock examples, reduced models, and ablations as diagnostics
  or comparisons. They do not replace the reference or satisfy acceptance for
  the full recurrent design.

Use the [acceptance gates](reports/04_EXPERIMENTS_AND_ACCEPTANCE.md) to distinguish
what a check proves from what still needs real integration evidence.

## Optional Antigravity workflow

When using Antigravity, see [the optional specialist roster](GEMINI.md).
It does not replace the preservation rules or acceptance gates above.
Delegation and external memory are not required to work in this repository.
