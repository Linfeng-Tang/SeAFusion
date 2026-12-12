"""CPU-only regression tests for MscEval's saved visualization.

Load only its palette and visualization methods so these tests do not import
training dependencies or execute evaluate.py's CUDA environment setup.
Run with: python -m unittest discover -s tests -v
"""
import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image


def load_visualizer():
    source = Path(__file__).resolve().parents[1] / 'evaluate.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    evaluator = next(node for node in tree.body
                     if isinstance(node, ast.ClassDef) and node.name == 'MscEval')
    methods = [node for node in evaluator.body
               if isinstance(node, ast.FunctionDef)
               and node.name in ('get_palette', 'visualize')]
    namespace = {'np': np, 'Image': Image}
    for method in methods:
        module = ast.Module(body=[method], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), namespace)
    cls = type('Visualizer', (), {method.name: namespace[method.name] for method in methods})
    return cls()


class VisualizeTest(unittest.TestCase):
    def setUp(self):
        self.visualizer = load_visualizer()

    def render(self, labels):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'prediction.png'
            self.visualizer.visualize(str(output), labels)
            with Image.open(output) as image:
                self.assertEqual(image.mode, 'RGB')
                return np.array(image)

    def test_every_palette_class_is_colored(self):
        labels = np.arange(9, dtype=np.uint8).reshape(3, 3)
        np.testing.assert_array_equal(self.render(labels), self.visualizer.get_palette()[labels])

    def test_single_foreground_class_is_colored(self):
        labels = np.ones((2, 3), dtype=np.uint8)
        expected = np.broadcast_to([64, 0, 128], (2, 3, 3))
        np.testing.assert_array_equal(self.render(labels), expected)

    def test_background_only_is_black(self):
        labels = np.zeros((2, 3), dtype=np.uint8)
        np.testing.assert_array_equal(self.render(labels), np.zeros((2, 3, 3)))

    def test_sparse_classes_and_ignore_label(self):
        labels = np.array([[0, 1, 8, 255]], dtype=np.uint8)
        expected = np.array([[[0, 0, 0], [64, 0, 128], [192, 64, 0], [0, 0, 0]]])
        np.testing.assert_array_equal(self.render(labels), expected)


if __name__ == '__main__':
    unittest.main()
