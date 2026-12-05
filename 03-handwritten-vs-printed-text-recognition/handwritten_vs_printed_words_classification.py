"""
Lab 01: Text Recognition in Images
Classify different types of text in images (handwritten vs. printed).

Source: Lab 1 PDF supplied in this conversation.
The original notebook used Google Drive paths. This script expects the
same four dataset folders under DATASET_PATH:

    data/
        train/handwritten/
        train/printed/
        test/handwritten/
        test/printed/

The bulk dataset was not included in the submitted PDF, so provide the
image folders before running this script.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from skimage.feature import hog
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.svm import SVC


# 1. SET PATHS AND PARAMETERS

DATASET_PATH = "data"

train_handwritten_dir = os.path.join(DATASET_PATH, "train", "handwritten")
train_printed_dir = os.path.join(DATASET_PATH, "train", "printed")
test_handwritten_dir = os.path.join(DATASET_PATH, "test", "handwritten")
test_printed_dir = os.path.join(DATASET_PATH, "test", "printed")

img_height, img_width = 180, 180


# 2. LOAD DATASET

def read_image_folder(folder, img_size=(img_height, img_width)):
    """Load and normalize all readable RGB images in a folder."""
    images = []

    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)

        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize(img_size)
            img_array = np.asarray(img)
            images.append(img_array)
        except Exception as error:
            print(f"Error loading image {img_path}: {error}")

    return np.asarray(images, dtype="float32") / 255.0


def shuffle_data(X, y):
    """Shuffle examples and labels together."""
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    return X[indices], y[indices]


def load_data():
    """Load handwritten and printed images and create binary labels."""
    X_handwritten_train = read_image_folder(train_handwritten_dir)
    X_printed_train = read_image_folder(train_printed_dir)
    X_handwritten_test = read_image_folder(test_handwritten_dir)
    X_printed_test = read_image_folder(test_printed_dir)

    # Create labels (0 = Handwritten, 1 = Printed)
    y_handwritten_train = np.zeros(X_handwritten_train.shape[0])
    y_printed_train = np.ones(X_printed_train.shape[0])
    y_handwritten_test = np.zeros(X_handwritten_test.shape[0])
    y_printed_test = np.ones(X_printed_test.shape[0])

    # Combine training and testing data
    X_train = np.concatenate(
        (X_handwritten_train, X_printed_train), axis=0
    )
    y_train = np.concatenate(
        (y_handwritten_train, y_printed_train), axis=0
    )
    X_test = np.concatenate(
        (X_handwritten_test, X_printed_test), axis=0
    )
    y_test = np.concatenate(
        (y_handwritten_test, y_printed_test), axis=0
    )

    X_train, y_train = shuffle_data(X_train, y_train)
    X_test, y_test = shuffle_data(X_test, y_test)

    return X_train, y_train, X_test, y_test


# 3. VISUALIZE SAMPLE IMAGES AND DATA DISTRIBUTION

def plot_sample_images(X, y, n_samples=15):
    plt.figure(figsize=(12, 8))

    for i in range(min(n_samples, len(X))):
        plt.subplot(3, 5, i + 1)
        plt.imshow(X[i])
        plt.title("Handwritten" if y[i] == 0 else "Printed")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def plot_data_distribution(y_train, y_test):
    plt.figure(figsize=(10, 4))

    # Training Data Distribution
    plt.subplot(1, 2, 1)
    plt.bar(
        ["Handwritten", "Printed"],
        [np.sum(y_train == 0), np.sum(y_train == 1)],
        color=["blue", "green"],
    )
    plt.title("Training Data Distribution")
    plt.ylabel("Number of Samples")

    # Testing Data Distribution
    plt.subplot(1, 2, 2)
    plt.bar(
        ["Handwritten", "Printed"],
        [np.sum(y_test == 0), np.sum(y_test == 1)],
        color=["blue", "green"],
    )
    plt.title("Testing Data Distribution")
    plt.ylabel("Number of Samples")

    plt.tight_layout()
    plt.show()


# 4. FEATURE EXTRACTION USING HOG

def extract_hog_features(images):
    hog_features = []

    for image in images:
        gray_image = cv2.cvtColor(
            (image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
        )
        features = hog(
            gray_image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True,
            transform_sqrt=True,
        )
        hog_features.append(features)

    return np.asarray(hog_features)


# 5. FEATURE SCALING

def scale_features(X_train_hog, X_test_hog):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_hog)
    X_test_scaled = scaler.transform(X_test_hog)
    return X_train_scaled, X_test_scaled, scaler


# 6. ENCODE LABELS

def encode_labels(y_train, y_test):
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    return y_train_encoded, y_test_encoded, label_encoder


# 7. INITIALIZE AND TRAIN SVM CLASSIFIER

def train_svm(X_train, y_train):
    svm_clf = SVC(kernel="linear", probability=True, random_state=42)
    svm_clf.fit(X_train, y_train)
    return svm_clf


# 8. PREDICT AND EVALUATE MODEL

def evaluate_model(model, X_val, y_val, X_test, y_test, label_encoder):
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    val_accuracy = accuracy_score(y_val, y_val_pred)
    print(f"Validation Accuracy: {val_accuracy:.4f}")

    target_names = [
        str(class_label) for class_label in label_encoder.classes_
    ]
    print(
        classification_report(
            y_val, y_val_pred, target_names=target_names
        )
    )

    test_accuracy = accuracy_score(y_test, y_test_pred)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("Test Classification Report:")
    print(
        classification_report(
            y_test, y_test_pred, target_names=target_names
        )
    )

    cm = confusion_matrix(y_test, y_test_pred)
    print("\nConfusion Matrix:")
    print(cm)

    return y_test_pred


# 9. CROSS-VALIDATION FOR SVM

def cross_validate_svm(model, X_train, y_train):
    print("Performing cross-validation...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print("Cross-validation scores:", cv_scores)
    print(f"Average Cross-validation Accuracy: {np.mean(cv_scores):.4f}")
    return cv_scores


# 10. HYPERPARAMETER TUNING USING GRID SEARCH

def tune_svm(X_train, y_train):
    param_grid = {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto"],
        "kernel": ["linear", "rbf", "poly"],
        "degree": [2, 3, 4],
    }

    grid_search = GridSearchCV(
        SVC(probability=True, random_state=42),
        param_grid,
        cv=5,
        verbose=2,
        n_jobs=-1,
        scoring="accuracy",
    )

    print("Starting Grid Search for hyperparameter tuning...")
    grid_search.fit(X_train, y_train)

    print("Best parameters found:", grid_search.best_params_)
    print(
        "Best cross-validation accuracy: "
        f"{grid_search.best_score_:.4f}"
    )

    return grid_search.best_estimator_


# 11. VISUALIZE PREDICTIONS

def display_predictions(X, y_true, y_pred, label_encoder, num_images=5):
    plt.figure(figsize=(15, 5))

    for i in range(min(num_images, len(X))):
        plt.subplot(1, num_images, i + 1)
        plt.imshow(X[i])
        true_label = label_encoder.inverse_transform([int(y_true[i])])[0]
        pred_label = label_encoder.inverse_transform([int(y_pred[i])])[0]
        plt.title(f"True: {true_label}\nPred: {pred_label}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    X_train, y_train, X_test, y_test = load_data()

    plot_sample_images(X_train, y_train)
    plot_data_distribution(y_train, y_test)

    print("Extracting HOG features from training data...")
    X_train_hog = extract_hog_features(X_train)
    print("Extracting HOG features from testing data...")
    X_test_hog = extract_hog_features(X_test)
    print("Feature extraction is done.")

    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train_hog, X_test_hog
    )
    print("Scaling is done.")

    y_train_encoded, y_test_encoded, label_encoder = encode_labels(
        y_train, y_test
    )
    print("Encoding is done.")

    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train_scaled,
        y_train_encoded,
        test_size=0.1,
        random_state=42,
    )
    print("Splitting is done.")

    print("Training SVM classifier...")
    svm_clf = train_svm(X_train_final, y_train_final)
    print("Training SVM classifier is done.")

    y_test_pred = evaluate_model(
        svm_clf,
        X_val,
        y_val,
        X_test_scaled,
        y_test_encoded,
        label_encoder,
    )

    cross_validate_svm(svm_clf, X_train_scaled, y_train_encoded)

    best_svm = tune_svm(X_train_scaled, y_train_encoded)
    best_test_pred = best_svm.predict(X_test_scaled)

    print(
        "Best SVM Test Accuracy: "
        f"{accuracy_score(y_test_encoded, best_test_pred):.4f}"
    )
    print("Best SVM Test Classification Report:")
    print(
        classification_report(
            y_test_encoded,
            best_test_pred,
            target_names=[
                str(class_label)
                for class_label in label_encoder.classes_
            ],
        )
    )
    print("\nConfusion Matrix for Best SVM:")
    print(confusion_matrix(y_test_encoded, best_test_pred))

    display_predictions(
        X_test,
        y_test_encoded,
        best_test_pred,
        label_encoder,
    )


if __name__ == "__main__":
    main()
