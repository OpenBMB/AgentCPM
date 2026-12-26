import unittest

from evaluate_and_report import question_scorer


class QuestionScorerTest(unittest.TestCase):
    def test_numeric_mismatch_does_not_fall_through_to_text_matching(self):
        for reference, answer in [
            ("2", "200"),
            ("2", "0.02"),
            ("5", "15"),
            ("7", "-7"),
            ("-7", "-7989"),
            ("1,234", "12,345"),
            ("1.5", "15"),
        ]:
            with self.subTest(reference=reference, answer=answer):
                self.assertFalse(question_scorer(answer, reference))

    def test_numeric_equivalents_and_explanations(self):
        for reference, answer in [
            ("2", "2"),
            ("7", "7 people"),
            ("7", "The answer is 7."),
            ("1,234", "1234"),
            ("-7", "-7.0"),
        ]:
            with self.subTest(reference=reference, answer=answer):
                self.assertTrue(question_scorer(answer, reference))
        self.assertTrue(question_scorer("7000", "7", scale="thousand"))

    def test_lists_and_text_still_allow_explanations(self):
        self.assertTrue(question_scorer("3 and 2", "2, 3"))
        self.assertTrue(question_scorer("Paris, France", "Paris"))


if __name__ == "__main__":
    unittest.main()
