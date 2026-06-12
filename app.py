from flask import Flask, render_template, request
import os
import tensorflow as tf
import numpy as np
# import numpy as np
print(np.__version__)
import json
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
print()
import pickle

# -------------------- INIT --------------------
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# -------------------- LOAD MODELS --------------------
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_skin_model.keras")

print("Model path:", MODEL_PATH)

image_model = load_model(MODEL_PATH, compile=False)


SYMPTOM_MODEL_PATH = os.path.join(BASE_DIR, "symptoms_model.pkl")

with open(SYMPTOM_MODEL_PATH, "rb") as f:
    symptom_model = pickle.load(f)
    
# Load classes
with open("classes.json", "r") as f:
    class_indices = json.load(f)

classes = [k for k, v in sorted(class_indices.items(), key=lambda x: x[1])]

# Symptom columns (IMPORTANT: same order as dataset)
symptom_columns = [
    "itching","redness","pain","pus","swelling",
    "dry_skin","burning","lumps","scaling","fever"
]

# -------------------- FUNCTIONS --------------------
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = image_model.predict(img_array)
    class_name = classes[np.argmax(pred)]
    confidence = float(np.max(pred))

    return class_name, confidence


def predict_symptoms(selected_symptoms):
    input_data = [0] * len(symptom_columns)

    for s in selected_symptoms:
        if s in symptom_columns:
            index = symptom_columns.index(s)
            input_data[index] = 1

    input_data = np.array(input_data).reshape(1, -1)
    result = symptom_model.predict(input_data)[0]

    return result


def final_prediction(img_result, sym_result):
    img_class, confidence = img_result

    if img_class == sym_result:
        return f"{img_class} (Confidence: {confidence*100:.2f}%)"
    else:
        return f"Image suggests {img_class}, Symptoms suggest {sym_result}"


# -------------------- ROUTES --------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # ---- IMAGE ----
    file = request.files["image"]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img_result = predict_image(filepath)

    # ---- SYMPTOMS ----
    selected_symptoms = request.form.getlist("symptoms")
    sym_result = predict_symptoms(selected_symptoms)

    # ---- FINAL ----
    final = final_prediction(img_result, sym_result)

    return render_template("index.html", result=final)


# -------------------- RUN --------------------
if __name__ == "__main__":
    app.run(debug=True)