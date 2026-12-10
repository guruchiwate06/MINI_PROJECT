from itertools import combinations, permutations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from docx import Document

from verify_evidence import HERE, ROOT, build, frozen_manifest, write_or_verify
from build_manuscripts import WORKS, build_word, build_latex, tokens

import sys
sys.path.insert(0, str(ROOT / "model_training/rail_care"))
from referral_selection import exact_additive, greedy, ordered_match


class MathVerification(unittest.TestCase):
    def test_selection_against_exhaustive_subsets(self):
        rng = Random(1425)
        for _ in range(120):
            x = sorted(rng.sample(range(23), rng.randrange(8)))
            weights = [rng.randint(-4, 5) for _ in x]
            budget, d = rng.randint(1, 5), rng.randint(0, 6)
            feasible = [s for k in range(budget+1) for s in combinations(range(len(x)), k)
                        if all(abs(x[i]-x[j]) > d for i, j in combinations(s, 2))]
            expected = min(feasible, key=lambda s: (-len(s), -sum(weights[i] for i in s), s))
            self.assertEqual(exact_additive(x, weights, budget, d), expected)

    def test_greedy_can_underfill_and_exact_uses_all_feasible_slots(self):
        self.assertEqual(greedy([0,5,10], [-2,-1,-2], 2, 5), (1,))
        self.assertEqual(exact_additive([0,5,10], [-2,-1,-2], 2, 5), (0,2))

    def test_matching_against_unrestricted_permutations(self):
        rng = Random(629)
        for _ in range(100):
            referrals = sorted(rng.sample(range(12), rng.randrange(5)))
            targets = [rng.randrange(12) for _ in range(rng.randrange(5))]
            tolerance = rng.randint(0, 4)
            choices = [(0, 0)]
            for k in range(1, min(len(referrals), len(targets))+1):
                for pair_left in combinations(referrals, k):
                    for pair_right in permutations(targets, k):
                        errors = [abs(a-b) for a, b in zip(pair_left,pair_right)]
                        if max(errors) <= tolerance:
                            choices.append((k, -sum(errors)))
            best, error = max(choices)
            self.assertEqual(ordered_match(referrals, targets, tolerance), (best, -error))

    def test_fixed_list_tolerance_is_monotonic(self):
        counts = [ordered_match([5, 25, 55], [9, 24, 59], tolerance)[0] for tolerance in range(7)]
        self.assertEqual(counts, [0, 1, 1, 1, 3, 3, 3])


class PublicationVerification(unittest.TestCase):
    def test_aggregate_inputs_and_outputs(self):
        manifest = frozen_manifest()
        self.assertEqual(len(manifest["files"]), 43)
        for name, content in build().items():
            write_or_verify(HERE / f"tables/{name}.csv", content, True)

    def test_broken_reference_and_unknown_directive_raise(self):
        with self.assertRaisesRegex(ValueError, "Unknown numbered"):
            list(tokens("Statement [99]."))
        with self.assertRaisesRegex(ValueError, "Unsupported directive"):
            list(tokens("@wrong identifier"))

    def test_generated_manuscript_native_equations_and_numeric_table(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            import subprocess
            subprocess.run([sys.executable, str(HERE/"reproduction/build_figures.py"), "--output", str(tmp), "--format", "png"],
                           check=True)
            for relative in WORKS:
                source = (HERE/f"{relative}.md").read_text(encoding="utf-8")
                appendix = relative.startswith("supplement")
                target = tmp / "file.docx"
                build_word(source, target, appendix, tmp)
                plain = Document(target)
                self.assertEqual(len(plain.inline_shapes), 5 if appendix else 3)
                self.assertEqual(len(plain.tables), 0 if appendix else 1)
                with ZipFile(target) as archive:
                    xml = archive.read("word/document.xml").decode()
                self.assertEqual(xml.count("<m:oMath>"), 0 if appendix else 2)
                if not appendix:
                    self.assertEqual([cell.text for cell in plain.tables[0].rows[3].cells], ["Local RF + TCN", "42", "42"])
                tex = tmp/"file.tex"
                build_latex(source, tex, appendix)
                self.assertNotIn("@figure", tex.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
