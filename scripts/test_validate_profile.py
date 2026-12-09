import unittest
from unittest.mock import patch

import validate_profile


class TestProfileValidation(unittest.TestCase):
    def check_invalid(self, projects, skills, pattern):
        config = {"sources": {"projects": "projects", "skills": "skills"}}
        with patch.object(validate_profile, "load_json", side_effect=[config, projects, skills]):
            with self.assertRaisesRegex(ValueError, pattern):
                validate_profile.validate()

    def test_blank_project_focus(self):
        self.check_invalid({"projects": [{"name": "Demo", "focus": " "}]}, {}, "nonblank name and focus")

    def test_case_insensitive_duplicate_name(self):
        self.check_invalid({"projects": [{"name": name, "focus": "ML"} for name in (" Demo", "DEMO")]}, {},
                           "duplicate project")

    def test_skill_group_is_not_a_string(self):
        self.check_invalid({"projects": [{"name": "Demo", "focus": "ML"}]}, {"languages": "Python"},
                           "skill group")
