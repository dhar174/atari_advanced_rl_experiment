import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS = REPO_ROOT / ".agents" / "skills"
SETUP = SKILLS / "conductor-setup"
STATUS = SKILLS / "conductor-status"
REQUIRED_STEPS = {
    "product.md": "Product Definition",
    "product-guidelines.md": "Product Guidelines",
    "tech-stack.md": "Technology Stack",
    "code_styleguides": "Code Style Guides",
    "workflow.md": "Workflow Configuration",
}


class ConductorSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="conductor project ")
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        self.conductor = self.project / "conductor"
        source = SETUP / "scripts" / "resume.py"
        self.script = source.relative_to(REPO_ROOT)
        installed = self.project / self.script
        installed.parent.mkdir(parents=True)
        shutil.copyfile(source, installed)

    def write_artifacts(self, *names):
        self.conductor.mkdir(exist_ok=True)
        for name in names:
            artifact = self.conductor / name
            if name == "code_styleguides":
                artifact.mkdir()
                (artifact / "python.md").write_text("# Python\n", encoding="utf-8")
            else:
                artifact.write_text(f"# {name}\n", encoding="utf-8")

    def audit(self, script=None):
        result = subprocess.run(
            [sys.executable, str(script or self.script)],
            cwd=self.project,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def assert_next_step(self, result, filename, step):
        self.assertIs(result["setup_complete"], False)
        self.assertEqual(result["next_step"], {"step": step, "file": filename})

    def test_documented_command_audits_the_project_root(self):
        content = (SETUP / "SKILL.md").read_text(encoding="utf-8")
        command_path = re.search(r"`python3 ([^`]+resume\.py)`", content)
        self.assertIsNotNone(command_path)
        self.write_artifacts(*REQUIRED_STEPS, "index.md")
        self.assertIs(self.audit(command_path[1])["setup_complete"], True)

    def test_complete_setup(self):
        self.write_artifacts(*REQUIRED_STEPS, "index.md")
        self.assertEqual(
            self.audit(),
            {
                "setup_complete": True,
                "checklist": dict.fromkeys(REQUIRED_STEPS, True),
                "next_step": None,
            },
        )

    def test_fresh_project_and_index_only_start_with_product_definition(self):
        fresh = self.audit()
        self.assert_next_step(fresh, "product.md", "Product Definition")
        self.assertEqual(fresh["checklist"], dict.fromkeys(REQUIRED_STEPS, False))
        self.write_artifacts("index.md")
        self.assertEqual(self.audit(), fresh)

    def test_index_with_any_required_artifact_missing_resumes_that_step(self):
        for missing, step in REQUIRED_STEPS.items():
            with self.subTest(missing=missing):
                self.write_artifacts(*(REQUIRED_STEPS.keys() - {missing}), "index.md")
                result = self.audit()
                self.assert_next_step(result, missing, step)
                self.assertEqual(
                    result["checklist"], {name: name != missing for name in REQUIRED_STEPS}
                )
                shutil.rmtree(self.conductor)

    def test_missing_index_resumes_at_index_generation(self):
        self.write_artifacts(*REQUIRED_STEPS)
        self.assert_next_step(self.audit(), "index.md", "Index Generation")

    def test_wrong_artifact_types_do_not_count_as_complete(self):
        self.write_artifacts(*REQUIRED_STEPS, "index.md")
        shutil.rmtree(self.conductor / "code_styleguides")
        (self.conductor / "code_styleguides").touch()
        self.assert_next_step(self.audit(), "code_styleguides", "Code Style Guides")
        (self.conductor / "code_styleguides").unlink()
        self.write_artifacts("code_styleguides")
        (self.conductor / "workflow.md").unlink()
        (self.conductor / "workflow.md").mkdir()
        self.assert_next_step(self.audit(), "workflow.md", "Workflow Configuration")
        (self.conductor / "workflow.md").rmdir()
        self.write_artifacts("workflow.md")
        (self.conductor / "index.md").unlink()
        (self.conductor / "index.md").mkdir()
        self.assert_next_step(self.audit(), "index.md", "Index Generation")


class ConductorStatusTests(unittest.TestCase):
    def test_documented_registry_patterns_accept_all_six_entries(self):
        content = (STATUS / "SKILL.md").read_text(encoding="utf-8")
        patterns = [re.compile(pattern) for pattern in re.findall(r"`(\^[^`]+)`", content)]
        self.assertEqual(len(patterns), 2)
        registry = """\
# Tracks Registry
- [ ] **Track: Pending**
*Link: [pending](./tracks/pending/index.md)*
- [~] **Track: Active**
*Link: [active](./tracks/active/index.md)*
- [x] **Track: Complete**
*Link: [complete](./tracks/complete/index.md)*
## [ ] Track: Legacy pending
## [~] Track: Legacy active
## [x] Track: Legacy complete
- [x] Task: Standalone task
## [~] Phase: Unrelated heading
- [?] **Track: Unsupported marker**
## [?] Track: Unsupported marker
"""
        markers = [
            match[1]
            for line in registry.splitlines()
            for pattern in patterns
            if (match := pattern.match(line))
        ]
        self.assertEqual(markers, [" ", "~", "x", " ", "~", "x"])


if __name__ == "__main__":
    unittest.main()
