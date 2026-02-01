import os
import cv2
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense,
    Flatten, Dropout, Input
)
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ---------- CONFIG ----------
BASE_PATH = "."
GENDERS = ["Male", "Female"]
EMOTIONS = ["Angry", "Happy", "Sad"]
IMG_SIZE = 224

os.makedirs("model", exist_ok=True)

X = []
y_emotion = []
y_gender = []

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------- LOAD DATA ----------
for gender_idx, gender in enumerate(GENDERS):
    for emotion_idx, emotion in enumerate(EMOTIONS):
        folder = os.path.join(BASE_PATH, gender, emotion)

        if not os.path.exists(folder):
            continue

        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) > 0:
                x, y_, w, h = faces[0]
                face = img[y_:y_+h, x:x+w]
            else:
                face = img  # fallback

            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
            X.append(face)
            y_emotion.append(emotion_idx)
            y_gender.append(gender_idx)

print(f"✅ Total samples: {len(X)}")

X = np.array(X, dtype="float32") / 255.0
y_emotion = to_categorical(y_emotion, num_classes=len(EMOTIONS))
y_gender = to_categorical(y_gender, num_classes=len(GENDERS))

# ---------- SPLIT ----------
X_train, X_test, yemo_train, yemo_test, ygen_train, ygen_test = train_test_split(
    X, y_emotion, y_gender, test_size=0.2, random_state=42
)

# ---------- MODEL ----------
inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = Conv2D(32, (3,3), activation="relu")(inputs)
x = MaxPooling2D(2,2)(x)

x = Conv2D(64, (3,3), activation="relu")(x)
x = MaxPooling2D(2,2)(x)

x = Conv2D(128, (3,3), activation="relu")(x)
x = MaxPooling2D(2,2)(x)

x = Flatten()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)

emotion_output = Dense(len(EMOTIONS), activation="softmax", name="emotion")(x)
gender_output = Dense(len(GENDERS), activation="softmax", name="gender")(x)

model = Model(inputs=inputs, outputs=[emotion_output, gender_output])

model.compile(
    optimizer="adam",
    loss={
        "emotion": "categorical_crossentropy",
        "gender": "categorical_crossentropy"
    },
    metrics={
        "emotion": "accuracy",
        "gender": "accuracy"
    }
)

# ---------- TRAIN ----------
model.fit(
    X_train,
    {"emotion": yemo_train, "gender": ygen_train},
    validation_data=(X_test, {"emotion": yemo_test, "gender": ygen_test}),
    epochs=15,
    batch_size=16
)

# ---------- SAVE ----------
model.save("model/emotion_gender_model.h5")
print("✅ Emotion + Gender model saved")
