import streamlit as st
import os
from PIL import Image
import numpy as np
import pickle
import tensorflow
from tensorflow.keras.preprocessing import image  # type: ignore
from tensorflow.keras.layers import GlobalMaxPooling2D  # type: ignore
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input  # type: ignore
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm

# Cache the feature list and filenames to avoid reloading
@st.cache_resource
def load_data():
    feature_list = np.array(pickle.load(open('embeddings.pkl','rb')))
    filenames = pickle.load(open('filenames.pkl','rb'))
    return feature_list, filenames

# Cache the model to avoid reloading on every interaction
@st.cache_resource
def load_model():
    model = ResNet50(weights='imagenet',include_top=False,input_shape=(224,224,3))
    model.trainable = False
    model = tensorflow.keras.Sequential([
        model,
        GlobalMaxPooling2D()
    ])
    return model

# Pre-fit the KNN model once and cache it
@st.cache_resource
def load_neighbors_model(feature_list):
    neighbors = NearestNeighbors(n_neighbors=6, algorithm='ball_tree', metric='euclidean')
    neighbors.fit(feature_list)
    return neighbors

feature_list, filenames = load_data()
model = load_model()
neighbors_model = load_neighbors_model(feature_list)

st.title('Fashion Recommender System')

def save_uploaded_file(uploaded_file):
    try:
        with open(os.path.join('uploads',uploaded_file.name),'wb') as f:
            f.write(uploaded_file.getbuffer())
        return 1
    except:
        return 0

def feature_extraction(img_path,model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img).flatten()
    normalized_result = result / norm(result)

    return normalized_result

def recommend(features, neighbors_model):
    distances, indices = neighbors_model.kneighbors([features])
    return indices

# steps
# file upload -> save
uploaded_file = st.file_uploader("Choose an image")
if uploaded_file is not None:
    if save_uploaded_file(uploaded_file):
        # display the file
        display_image = Image.open(uploaded_file)
        st.image(display_image)
        # feature extract
        features = feature_extraction(os.path.join("uploads",uploaded_file.name),model)
        #st.text(features)
        # recommendation
        indices = recommend(features, neighbors_model)
        # show
        col1,col2,col3,col4,col5 = st.columns(5)

        with col1:
            st.image(filenames[indices[0][0]])
        with col2:
            st.image(filenames[indices[0][1]])
        with col3:
            st.image(filenames[indices[0][2]])
        with col4:
            st.image(filenames[indices[0][3]])
        with col5:
            st.image(filenames[indices[0][4]])
    else:
        st.header("Some error occurred in file upload")

# run command in terminal to run the app
# python.exe -m streamlit run main.py
