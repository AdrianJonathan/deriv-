#!/usr/bin/env python3
"""
Lightweight Pipeline Core Unit Logic Testing Validation
"""

import unittest
from main import preprocess_text, extract_and_repair_json, ClassificationPayload

class TestTicketTriagePipelineLogic(unittest.TestCase):

    def test_deterministic_text_preprocessing(self):
        """Verifies normalization logic handles noisy layout markers cleanly."""
        raw_input = "  Hello   World! \n This has repeated \t spacing elements.  "
        cleaned, char_count, word_count = preprocess_text(raw_input)
        
        self.assertEqual(cleaned, "Hello World! This has repeated spacing elements.")
        self.assertEqual(word_count, 7)
        self.assertEqual(char_count, len(cleaned))

    def test_robustness_json_repair_path_handles_conversational_clutter(self):
        """Validates capability to isolate true object constructs wrapped in text noise."""
        raw_llm_output = "Sure thing, friend! Here is your expected payload:\n```json\n{\"category\": \"billing\", \"urgency\": \"low\", \"confidence\": 0.99, \"reasoning_summary\": \"All good\", \"needs_human_review\": false}\n
```\nHope this helps layout your tasks!"
        parsed_dict = extract_and_repair_json(raw_llm_output)
        
        self.assertEqual(parsed_dict["category"], "billing")
        self.assertEqual(parsed_dict["confidence"], 0.99)

    def test_pydantic_schema_invariants_raises_on_out_of_bounds_confidence(self):
        """Ensures invalid numbers trip validation rules inside payload wrappers."""
        bad_payload = {
            "category": "billing",
            "urgency": "low",
            "confidence": 1.5, # Out of range (max 1.0)
            "reasoning_summary": "Should explode",
            "needs_human_review": False
        }
        with self.assertRaises(Exception):
            ClassificationPayload(**bad_payload)

if __name__ == "__main__":
    unittest.main()