import unittest

from benchmark import (
    BM25,
    Case,
    Document,
    evaluate,
    make_dataset,
    make_report,
    response,
    retrieve,
    score_case,
)


class BenchmarkTests(unittest.TestCase):
    def test_dataset_is_deterministic_and_splits_do_not_share_schools(self):
        dev_docs, dev_cases = make_dataset("dev", 42)
        test_docs, test_cases = make_dataset("test", 42)
        self.assertEqual((dev_docs, dev_cases), make_dataset("dev", 42))
        self.assertTrue(
            {d.school for d in dev_docs}.isdisjoint(d.school for d in test_docs)
        )
        self.assertEqual(len(test_cases), 96)

    def test_every_answerable_case_has_matching_evidence(self):
        docs, cases = make_dataset("test", 42)
        by_id = {doc.id: doc for doc in docs}
        self.assertEqual(len(by_id), len(docs))
        for case in cases:
            if case.status == "answered":
                doc = by_id[case.source]
                self.assertEqual(doc.school, case.school)
                self.assertIn(doc.term, case.question)
                self.assertIn(f"Policy value: {case.answer}", doc.text)
            else:
                self.assertIsNone(case.source)

    def test_filter_can_keep_an_old_version(self):
        older = Document("a", "Aster", "2030-S1", "withdrawal")
        newer = Document("b", "Aster", "2030-S2", "withdrawal")
        self.assertEqual(retrieve([older, newer], [1, 2], 1), [newer])
        self.assertEqual(retrieve([older, newer], [1, 2], 1, older.term), [older])

    def test_retrieval_filters_before_cutoff(self):
        old = Document("old", "Aster", "2030-S1", "refund")
        new = Document("new", "Aster", "2030-S2", "refund")
        self.assertEqual(retrieve([old, new], [9, 1], 1, new.term), [new])

    def test_query_with_no_overlap_gets_no_bm25_results(self):
        doc = Document("x", "Aster", "2030-S1", "withdrawal")
        self.assertEqual(retrieve([doc], BM25([doc]).scores("zzz"), 3), [])

    def test_correct_value_with_wrong_citation_is_not_joint_correct(self):
        case = Case("q", "Aster", "question", "historical", "answered", "week 2", "a")
        doc = Document("a", "Aster", "2030-S1", "Policy value: week 2")
        result = score_case(case, [doc], response("answered", "week 2", "b"))
        self.assertTrue(result["answer_exact"])
        self.assertFalse(result["citation_correct"])
        self.assertFalse(result["joint_correct"])

    def test_citation_must_have_been_in_context(self):
        case = Case("q", "Aster", "question", "historical", "answered", "week 2", "a")
        result = score_case(case, [], response("answered", "week 2", "a"))
        self.assertFalse(result["retrieval_hit"])
        self.assertFalse(result["citation_correct"])

    def test_clarification_is_shared_by_all_methods(self):
        docs, cases = make_dataset("dev", 42)
        case = next(case for case in cases if case.status == "clarify")
        rows = evaluate(docs, [case], 3, None, None)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["prediction"]["status"] == "clarify" for row in rows))
        self.assertTrue(all(row["retrieval_hit"] is None for row in rows))

    def test_end_to_end_report(self):
        docs, cases = make_dataset("dev", 42)
        rows = evaluate(docs, cases, 3, None, None)
        self.assertEqual(len(rows), 6 * len(cases))
        report = make_report(rows, {
            "split": "dev", "seed": 42, "k": 3, "reader": "extractive",
        })
        self.assertIn("Paired changes", report)
        self.assertIn("bm25+term", report)


if __name__ == "__main__":
    unittest.main()