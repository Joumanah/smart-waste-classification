
# Import the required libraries.
import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Configure the application page.
st.set_page_config(page_title="Smart Waste Classification", page_icon="♻️")

# Load the trained model and preprocessing components.
@st.cache_resource
def load_models():
    model = joblib.load("svm_model.pkl")
    scaler = joblib.load("scaler.pkl")
    classes = joblib.load("classes.pkl")
    extractor = tf.keras.models.load_model(
        "feature_extractor.keras", compile=False
    )
    return model, scaler, classes, extractor

model, scaler, classes, extractor = load_models()

# Define the recycling categories used in the project.
recyclable = {
    "BOTTLE": True,
    "CAN": True,
    "PAPER": True,
    "JUICE_BOX": True,
    "MILK_CARTON": True,
    "PLASTIC": True,
    "STYROFOAM": False,
    "UTENSIL": False
}

# Display the application title and description.
st.title("♻️ Smart Waste Classification")
st.write("Upload an image to identify its waste category and recyclability.")

# Allow the user to upload an image.
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Convert and display the uploaded image.
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    if st.button("Classify Waste"):

        # Resize the image and apply MobileNetV2 preprocessing.
        img = tf.image.resize(np.array(image), (224, 224))
        img = np.expand_dims(img.numpy(), axis=0)
        img = preprocess_input(img)

        # Extract and standardize image features.
        features = extractor.predict(img, verbose=0)
        features = scaler.transform(features)

        # Predict the waste category using the trained SVM model.
        prediction = model.predict(features)[0]
        waste_class = classes[int(prediction)]

        # Display the predicted waste category.
        st.subheader("Classification Result")
        st.write("Predicted Class:", waste_class)

        # Display recyclability according to the project's mapping.
        if recyclable[waste_class]:
            st.success("♻️ Recyclable")
        else:
            st.warning("Non-recyclable")

# Display the model's test performance.
st.divider()
st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("SVM Accuracy", "89.95%")
col2.metric("Recyclability Accuracy", "91.5%")
