"""Determines the next unblocked setup step in the Conductor workflow.

Modified for this repository to validate the full setup scaffold.
"""

import json
import sys
from pathlib import Path


def determine_resumption():
  """Checks existing setup artifacts and returns the next unblocked step."""
  conductor_dir = Path("conductor")
  chain = [
      ("product.md", "Product Definition"),
      ("product-guidelines.md", "Product Guidelines"),
      ("tech-stack.md", "Technology Stack"),
      ("code_styleguides", "Code Style Guides"),
      ("workflow.md", "Workflow Configuration"),
  ]

  checklist = {}
  for filename, _ in chain:
    path = conductor_dir / filename
    checklist[filename] = (
        path.is_dir() if filename == "code_styleguides" else path.is_file()
    )

  next_step = None
  for filename, step_name in chain:
    if not checklist[filename]:
      next_step = {
          "step": step_name,
          "file": filename,
      }
      break

  if next_step is None and not (conductor_dir / "index.md").is_file():
    next_step = {"step": "Index Generation", "file": "index.md"}

  return {
      "setup_complete": next_step is None,
      "checklist": checklist,
      "next_step": next_step,
  }


if __name__ == "__main__":
  result = determine_resumption()
  print(json.dumps(result, indent=2))
  sys.exit(0)
