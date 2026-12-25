import unittest
import numpy as np
from PIL import Image, ImageDraw
from deep_learning_lab.perceptron import Perceptron
from deep_learning_lab.digit_app import prepare_image
from deep_learning_lab.regression import make_data


class LabTests(unittest.TestCase):
    def test_and_gate(self):
        x = [[0,0], [0,1], [1,0], [1,1]]
        y = [0,0,0,1]
        model = Perceptron().fit(x, y)
        self.assertEqual([model.predict_one(r) for r in x], y)

    def test_splits(self):
        train, val, test = make_data()
        self.assertEqual([len(x[0]) for x in (train, val, test)], [420, 90, 90])

    def test_blank_canvas(self):
        with self.assertRaises(ValueError):
            prepare_image(Image.new("L", (280,280), 0))

    def test_canvas_shape_and_range(self):
        image = Image.new("L", (280,280), 0)
        ImageDraw.Draw(image).line((140,40,140,230), fill=255, width=18)
        x = prepare_image(image)
        self.assertEqual(x.shape, (1,784))
        self.assertTrue(np.all((0 <= x) & (x <= 1)))


if __name__ == "__main__":
    unittest.main()
