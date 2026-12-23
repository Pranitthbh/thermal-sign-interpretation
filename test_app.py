"""Run with: .venv/bin/python -m unittest"""
import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import app as web


def upload(data, name='hand.png'):
    return web.app.test_client().post(
        '/predict', data={'image': (io.BytesIO(data), name)}, follow_redirects=True)


class PredictTest(unittest.TestCase):
    png = cv2.imencode('.png', np.zeros((224, 224, 3), np.uint8))[1].tobytes()

    def test_prediction_needs_no_login(self):
        page = upload(self.png).text
        self.assertIn('Predicted sign', page)
        self.assertIn('data:image/png;base64,', page)

    def test_confidence_is_rounded(self):
        with patch.object(web, 'predict_from_path', return_value=('PALM', 0.74532866)):
            self.assertIn('74.5%', upload(self.png).text)

    def test_clear_error_messages(self):
        self.assertIn('choose an image first', upload(b'', '').text)
        self.assertIn('not supported', upload(b'x', 'notes.txt').text)
        self.assertIn('could not read this image', upload(b'not an image').text)
        self.assertIn('too large', upload(b'x' * (11 * 1024 * 1024)).text)

    def test_sample_image_can_be_predicted(self):
        sample = web.app.test_client().get('/static/sample.jpg')
        self.assertEqual(sample.status_code, 200)
        self.assertIn('SUPER', upload(sample.data, 'sample.jpg').text.split('id="signs"')[0])

    def test_missing_model_shows_message(self):
        with patch.object(web, 'model', None):
            self.assertIn('model file', upload(self.png).text)


if __name__ == '__main__':
    unittest.main()
