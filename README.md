# Thermal-Aided Sign Interpretation

A web app that reads a hand sign from a thermal image. It knows four signs: **FIST, ONE, PALM and SUPER**.
It was a team Bachelor of Engineering final-year project at Malnad College of Engineering, Hassan (2025-26).

**Team:** Pranith Bychanahalli Hiriyannagowda (Pranith B H in the papers below), Prajwal, Prajwal H R and Benaka Raj

![Demo: choose an image, press Predict sign, and see the sign SUPER with 74.5% confidence](demo.gif)

*A real prediction on one image from our dataset.*

## How it works

1. You upload a thermal image of one hand, or press "Try a sample image". No login is needed.
2. OpenCV turns it to grayscale, resizes it to 128x128, improves the contrast and reduces noise.
3. A MobileNetV2 model (transfer learning from ImageNet, TensorFlow/Keras) picks one of the four signs.
4. The page shows the sign and the confidence score.

Uploaded images are not kept. They are deleted right after the prediction.

![The app after a prediction: the sign SUPER with 74.5% confidence](screenshot.jpg)

## Run it

You need Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Open http://127.0.0.1:5000. On a Mac, `localhost:5000` may open a macOS service instead.

Run the tests with `.venv/bin/python -m unittest`.

## Dataset

We made the dataset ourselves:

- 53 volunteers took part. They signed a consent form, and we photographed their hands with a Fluke TiS20 thermal camera.
- We cropped the images and sorted them into four classes.
- This version of the project has 272 images: FIST 67, ONE 69, PALM 68, SUPER 68.

The full dataset is not shared here, because the images come from volunteers. Only one image, with no name or personal details, appears in the demo and as the sample image in the app.

## Results

These numbers are from the original project report, on 41 test images. We ran the saved model again on the same test split and got the same numbers:

| Sign | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| FIST | 1.00 | 0.80 | 0.89 | 10 |
| ONE | 1.00 | 1.00 | 1.00 | 11 |
| PALM | 0.69 | 0.90 | 0.78 | 10 |
| SUPER | 0.89 | 0.80 | 0.84 | 10 |
| **Accuracy** | | | **0.88** | **41** |

## Papers

We presented a paper about this project at a conference and published an earlier review paper in a journal:

> Krishna Swaroop A, Sannidhan M S, C M Naveen Kumar, Prajwal, Pranith B H, Prajwal H R and Benaka Raj. *Transfer Learning with MobileNetV2 for Efficient Hand Sign Detection.* Presented at the International Conference on Artificial Intelligence in Engineering Systems (ICAIES 2025), Rajeev Institute of Technology, Hassan, India, 26-27 December 2025.
>
> Krishna Swaroop A, Prajwal, Pranith B H, Prajwal H R and Benaka Raj. *Thermal-Aided Real Time Sign Interpretation: A Comprehensive Review.* International Journal of Scientific Research in Engineering and Management (IJSREM), vol. 9, no. 6, June 2025. https://doi.org/10.55041/ijsrem50106

## Limits

- The dataset is small. This is a likely reason why the accuracy is lower than in studies with thousands of images.
- With only 41 test images, one image changes the accuracy by about 2.4 points.
- The test images were chosen at random, not by person. The same person's hand may be in both training and test images, so accuracy on new people may be lower.
- The model always picks one of the four signs, even if the image shows something else.
