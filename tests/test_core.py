import math
import tempfile
import unittest
from pathlib import Path

from qart.core import advantages, atomic_json, read_json, put_immutable, prompt_hash, extract_boxed


class PureTests(unittest.TestCase):
    def test_group_advantages_population_std(self):
        a, mean, std = advantages([1, 0, 0, 0])
        self.assertAlmostEqual(mean, .25)
        self.assertAlmostEqual(std, math.sqrt(.1875))
        self.assertAlmostEqual(sum(a), 0)
        self.assertGreater(a[0], 1.7)
        self.assertEqual(advantages([0]*8)[0], [0.0]*8)
        self.assertEqual(advantages([1]*8)[0], [0.0]*8)

    def test_immutable_and_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'batch.json'
            put_immutable(p, {'step': 1})
            with self.assertRaises(FileExistsError):
                put_immutable(p, {'step': 2})
            self.assertEqual(read_json(p)['step'], 1)
            atomic_json(Path(d)/'state.json', {'cursor': 2})
            self.assertEqual(read_json(Path(d)/'state.json')['cursor'], 2)

    def test_boxed_and_duplicate_identity(self):
        self.assertEqual(extract_boxed(r'x \boxed{\frac{1}{2}}'), r'\frac{1}{2}')
        self.assertEqual(extract_boxed(r'\boxed{3} then \boxed{4}'), '4')
        self.assertIsNone(extract_boxed(r'\boxed{broken'))
        self.assertEqual(prompt_hash('hello   world'), prompt_hash('hello world'))

    def test_json_receipt_erases_library_string_subclasses(self):
        class LibraryVersion(str):
            pass
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'receipt.json'
            atomic_json(p, {'device': {'torch': LibraryVersion('2.6.0+cu124')}})
            receipt = read_json(p)
            self.assertIs(type(receipt['device']['torch']), str)
            self.assertEqual(receipt['device']['torch'], '2.6.0+cu124')


if __name__ == '__main__':
    unittest.main()
