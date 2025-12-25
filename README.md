# Fashion Recommender System
A Deep Learning based Fashion Recommender System using ResNet50

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data Files

The following files are **not included** in this repository due to size limits:
- `embeddings.pkl` (348 MB)
- `filenames.pkl`
- `images/` folder (44,441 images)

**Option A: Generate embeddings yourself**
```bash
# Place your fashion images in the 'images/' folder
# Then run:
python app.py
```
This will generate `embeddings.pkl` and `filenames.pkl` automatically.

**Option B: Download pre-generated files**
- Download `embeddings.pkl` and `filenames.pkl` from [cloud storage link]
- Download `images/` dataset from [cloud storage link]
- Place them in the project root directory

### 3. Run the Application
```bash
streamlit run main.py
```

## Project Structure
- `app.py` - Generates embeddings from images
- `main.py` - Streamlit web application
- `test.py` - Test script for recommendations
- `requirements.txt` - Python dependencies

## Note on Large Files
See `GITHUB_LARGE_FILES_GUIDE.md` for details on handling large files with GitHub.
