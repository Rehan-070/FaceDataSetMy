import cv2
import numpy as np
import urllib.request
from tkinter import Tk, Button, Label, filedialog, Entry, StringVar
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

# -------- CONFIG --------
IMG_SIZE = 224
EMOTIONS = ["Angry", "Happy", "Sad"]
GENDERS = ["Male", "Female"]

# Load multitask model
model = load_model("model/emotion_gender_model.h5")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------- CORE LOGIC --------

def process_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        result_label.config(text="No face detected ❌")
        return

    (x, y, w, h) = faces[0]
    face = img[y:y+h, x:x+w]
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = face / 255.0
    face = np.reshape(face, (1, IMG_SIZE, IMG_SIZE, 3))

    emotion_pred, gender_pred = model.predict(face, verbose=0)

    emo_idx = np.argmax(emotion_pred[0])
    gen_idx = np.argmax(gender_pred[0])

    emo_conf = emotion_pred[0][emo_idx] * 100
    gen_conf = gender_pred[0][gen_idx] * 100

    result_label.config(
        text=f"Gender: {GENDERS[gen_idx]} – {gen_conf:.1f}%\n"
             f"Emotion: {EMOTIONS[emo_idx]} – {emo_conf:.1f}%"
    )


def show_image(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).resize((250, 250))
    tk_img = ImageTk.PhotoImage(pil_img)

    image_label.config(image=tk_img)
    image_label.image = tk_img


# -------- INPUT OPTIONS --------

def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )
    if not file_path:
        return

    img = cv2.imread(file_path)
    show_image(img)
    process_image(img)


def load_from_url():
    url = url_var.get()
    if not url:
        return

    try:
        resp = urllib.request.urlopen(url)
        image_np = np.asarray(bytearray(resp.read()), dtype=np.uint8)
        img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

        show_image(img)
        process_image(img)
    except:
        result_label.config(text="Invalid image URL ❌")


def open_camera():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        result_label.config(text="Camera not accessible ❌")
        return

    result_label.config(
        text="Camera ON | Press C to Capture | Q to Quit"
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

        cv2.imshow("Camera", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            cap.release()
            cv2.destroyAllWindows()
            show_image(frame)
            process_image(frame)
            break

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# -------- UI --------

root = Tk()
root.title("Emotion + Gender Detector")
root.geometry("420x620")

image_label = Label(root)
image_label.pack(pady=10)

Button(root, text="Upload Image", command=upload_image, font=("Arial", 13)).pack(pady=5)

url_var = StringVar()
Entry(root, textvariable=url_var, width=40).pack(pady=5)

Button(root, text="Load Image from URL", command=load_from_url, font=("Arial", 12)).pack(pady=5)

Button(root, text="Open Camera", command=open_camera, font=("Arial", 13)).pack(pady=10)

result_label = Label(root, text="Gender: ---\nEmotion: ---", font=("Arial", 15))
result_label.pack(pady=20)

root.mainloop()
