# 🌱 Plant Species Detector

Upload a flower photo to see which of five flower classes MobileNetV2 predicts, along with its three highest scores. The Docker image includes the trained model, its labels, and the Streamlit interface. Inference runs locally on your CPU.

## Run the image

Start Docker Desktop (or Docker Engine on Linux). Run this command to pull the published image and launch the app.

```sh
docker run --rm -p 127.0.0.1:8501:8501 ghcr.io/achrafbouiguigne/streamlit:latest
```

Open [localhost:8501](http://localhost:8501), select **Browse files**, and upload a JPG or PNG. Docker downloads the image on the first run. Press **Ctrl+C** in the terminal to stop the app. If port 8501 is busy, change the mapping to `127.0.0.1:8502:8501` and open [localhost:8502](http://localhost:8502).

## What the scores mean

The model resizes each RGB image to 160 × 160 pixels and returns scores for **dandelion, daisy, tulips, sunflowers, and roses**. It always ranks these five classes, even if the photo shows something else.

On the held-out `tf_flowers` test split, MobileNetV2 classified **593 of 642 images correctly (92.4%)**, including **110 of 116 sunflowers**. Read each row of the matrix as the true flower class and each column as the prediction.

![MobileNetV2 confusion matrix showing test results for the five flower classes](mobilenet_v2_confusion_matrix.png)

## Build from source

From the repository directory, build the image, run the included inference check, and launch the app.

```sh
docker build -t plant-species-detector:local .
docker run --rm plant-species-detector:local python test_model.py
docker run --rm -p 127.0.0.1:8501:8501 plant-species-detector:local
```

The inference check loads the bundled export, verifies its input and output shapes, and checks that its five probabilities sum to one.

## Training and publishing

The [Colab notebook](plant_species_corrected.ipynb) trains and evaluates the models, then checks the saved MobileNetV2 export. To update the app after retraining, replace `best_plant_species_model.keras` and `species_labels.json` together and rebuild the image.

The [GitHub Actions workflow](.github/workflows/image.yml) builds a Linux AMD64 image on pushes to `main`, runs the inference check, and publishes the tested image to GitHub Container Registry with both `latest` and the Git commit SHA as tags. For anonymous pulls, the maintainer must make the container package public in its GitHub package settings.
