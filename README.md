# Age and Gender Prediction using VGG16 Transfer Learning

This project implements a deep learning model to predict age and gender from facial images. It leverages the power of transfer learning with the VGG16 architecture, fine-tuned on the UTKFace dataset.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Usage](#usage)
- [Installation](#installation)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

The goal of this project is to build and train a convolutional neural network (CNN) capable of accurately predicting a person's age and gender from a given image. This is a multi-output regression (age) and classification (gender) task. The model is built using Keras and TensorFlow, employing data augmentation and a pre-trained VGG16 model as a feature extractor.

## Dataset

The project uses the **UTKFace dataset**, which is a large-scale face dataset with annotations of age, gender, and ethnicity. It contains over 20,000 facial images. For this project, we specifically focus on age and gender prediction. The dataset is pre-processed and split into training and testing sets.

**Dataset Source:** [UTKFace-new on KaggleHub](https://kagglehub.com/jangedoo/utkface-new)

## Model Architecture

The model is based on the **VGG16** convolutional base, pre-trained on ImageNet, with its layers frozen to act as a fixed feature extractor. On top of the VGG16 base, custom heads are added for age regression and gender classification:

-   **Input Layer:** `(224, 224, 3)` for RGB images.
-   **VGG16 Base:** Pre-trained on ImageNet, `include_top=False` to remove the original classification head. The base layers are `trainable = False`.
-   **Feature Extraction:** `Flatten` layer to convert the VGG16 output into a 1D vector.
-   **Age Head (Regression):**
    -   `Dense(512, activation="relu")`
    -   `BatchNormalization()`
    -   `Dropout(0.4)`
    -   `Dense(512, activation="relu")`
    -   `BatchNormalization()`
    -   `Dropout(0.3)`
    -   `Dense(256, activation="relu")`
    -   `BatchNormalization()`
    -   `Dropout(0.2)`
    -   `Dense(1, activation="linear", name="age")` for age prediction.
-   **Gender Head (Classification):**
    -   `Dense(512, activation="relu")`
    -   `BatchNormalization()`
    -   `Dropout(0.4)`
    -   `Dense(256, activation="relu")`
    -   `BatchNormalization()`
    -   `Dropout(0.3)`
    -   `Dense(1, activation="sigmoid", name="gender")` for binary gender classification.

The model is compiled with `Adam` optimizer, `mae` loss for age, and `binary_crossentropy` loss for gender. A `loss_weight` of 99 is applied to the gender loss to give it more importance during training.

## Results

After training for 15 epochs, the model achieved the following performance metrics on the test set:

-   **Age Mean Absolute Error (MAE):** Approximately **7.62**
-   **Gender Accuracy:** Approximately **87.89%**

The training history plots show the progression of validation MAE for age and validation accuracy for gender over the epochs, indicating convergence and performance.

## Usage

To use this model for predicting age and gender on a new image, you can load the trained model and preprocess your image accordingly. The `ba2e98cd` cell demonstrates how to load an image, preprocess it, and get predictions.

```python
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
from keras.models import load_model # Assuming you've saved your model

# Load the saved model
model = load_model('age_gender_vgg16_model.keras')

image_path = 'path/to/your/image.jpg' # Replace with your image path

try:
    img = image.load_img(image_path, target_size=(224, 224))
    plt.imshow(img)
    plt.title('Input Image')
    plt.axis('off')
    plt.show()

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    processed_img = img_array / 255.0

    predictions = model.predict(processed_img)

    predicted_age = predictions[0][0][0]
    predicted_gender_prob = predictions[1][0][0]
    predicted_gender = 'Female' if predicted_gender_prob >= 0.5 else 'Male'

    print(f"Predicted Age: {predicted_age:.2f}")
    print(f"Predicted Gender: {predicted_gender}")

except FileNotFoundError:
    print(f"Error: The file '{image_path}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")
```

## Installation

To run this project, you will need the following libraries. You can install them using pip:

```bash
pip install tensorflow keras pandas numpy matplotlib scikit-learn kagglehub
```

Ensure you have Graphviz installed for plotting the model architecture:

```bash
!apt-get update -qq
!apt-get install -qq -y graphviz
!pip install -q pydot graphviz
```

## Contributing

Contributions are welcome! Please feel free to open issues or submit pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
