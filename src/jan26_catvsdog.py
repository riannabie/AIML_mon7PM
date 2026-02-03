from fastai.vision.all import *
import streamlit as st

def cat_or_dog(file_name):
    if file_name[0].isupper():
        return "CAT"
    else:
        return "DOG"

cat_vs_dog_model = load_learner("models/cat_vs_dog_model_fastai_2_8_4.pkl")

st.markdown("<h1 style='color: blue;'>cat or dog classifier ₍₍⚞(˶˃ ᵕ ˂˶)⚟⁾⁾</h1>", unsafe_allow_html=True)
st.text("created by brianna ta")

uploaded_file = st.file_uploader("upload an image (.jpg, .jpeg, .png)...", type=["jpg", "png", "jpeg"])
if uploaded_file:
    real_img = PILImage.create(uploaded_file)
    resized_img = real_img.resize((224, 224), Image.NEAREST)
    prediction = cat_vs_dog_model.predict(resized_img)
    print(prediction)
    index = int(prediction[1])
    confidence_level = prediction[2][index] * 100

    if confidence_level > 90:
        label = f"It is a {prediction[0]} with {confidence_level:.2f}% confidence."
    else:
        label = f"WARNING. Not sure with {prediction[0]}% confidence"
    st.text(label)
    st.image(uploaded_file)

# run in terminal with: streamlit run src/jan26_catvsdog.py
