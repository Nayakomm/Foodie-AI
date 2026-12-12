# 🍛 FOODIE AI – Indian Food Discovery & Recommendation System

### Discover • Explore • Enjoy

FOODIE AI is an interactive Indian food discovery and recommendation web application built using Python, Streamlit, and Machine Learning.

The application helps users explore India's diverse culinary heritage, discover traditional dishes from different states, search for Indian foods, and receive personalized food recommendations using a content-based recommendation system.

---

## 🌟 Project Overview

India is known for its diverse food culture, with each region offering unique dishes, ingredients, flavors, and cooking techniques.

FOODIE AI makes food discovery easier by providing an interactive platform where users can:

- Explore different Indian dishes.
- Search for food by name.
- Discover regional Indian cuisines.
- View food information and images.
- Get AI-powered food recommendations.
- Find similar dishes based on food characteristics.

---

## ✨ Features

### 🏠 1. Home Page
- Premium dark-themed user interface.
- Attractive landing page.
- Introduction to Indian cuisine.
- Easy navigation between sections.

### 🍛 2. Explore Indian Foods
- Browse Indian dishes.
- Search foods using a search bar.
- Explore dishes from different Indian states.
- View food details.
- Display food images.

### 🤖 3. AI Food Recommendations
- Content-based recommendation system.
- TF-IDF vectorization.
- Cosine similarity.
- Find similar Indian dishes.
- Generate recommendations based on food characteristics.

### 🔎 4. Food Search
- Search dishes by name.
- Quickly find specific Indian foods.
- Easy-to-use search interface.

### 🎨 5. Professional UI
- Premium dark theme.
- Orange accent colors.
- Custom CSS styling.
- Responsive Streamlit layout.
- Interactive components.

---

## 🧠 Machine Learning Approach

FOODIE AI uses a **Content-Based Filtering Recommendation System**.

The recommendation engine analyzes food characteristics and identifies dishes with similar features.

### Technologies Used

**1. TF-IDF Vectorization**

TF-IDF (Term Frequency–Inverse Document Frequency) converts textual food information into numerical feature vectors.

**2. Cosine Similarity**

Cosine similarity measures the similarity between food feature vectors.

It helps identify dishes that have similar characteristics.

### Recommendation Workflow

```text
Indian Food Dataset
        |
        v
Data Preprocessing
        |
        v
Feature Extraction
        |
        v
TF-IDF Vectorization
        |
        v
Cosine Similarity
        |
        v
Food Recommendation
        |
        v
Display Recommended Dishes
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Streamlit | Web Application |
| Pandas | Data Manipulation |
| NumPy | Numerical Operations |
| Scikit-learn | Machine Learning |
| TF-IDF | Feature Extraction |
| Cosine Similarity | Recommendation Algorithm |
| Requests | Image/Data Requests |
| HTML & CSS | UI Customization |
| Git & GitHub | Version Control |

---

## 📂 Project Structure

```text
FOODIE_AI/
│
├── app.py
│
├── dataset/
│   └── indian_food.csv
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
│
└── README.md
```

---

## 📊 Dataset Information

The project uses an Indian Food Dataset containing information about traditional Indian dishes.

The dataset includes the following columns:

| Column | Description |
|---|---|
| name | Name of the food |
| ingredients | Ingredients used |
| diet | Vegetarian or non-vegetarian |
| prep_time | Preparation time |
| cook_time | Cooking time |
| flavor_profile | Flavor characteristics |
| course | Food course |
| state | Indian state |
| region | Geographical region |

**Dataset:** Indian Food Dataset

---

## ⚙️ Installation and Setup

Follow these steps to run FOODIE AI on your local machine.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd FOODIE_AI
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

### Step 5: Open in Browser

Streamlit will provide a local URL:

```text
http://localhost:8501
```

Open this URL in your browser to explore FOODIE AI.

---

## 📦 Requirements

The application requires Python and the following libraries:

- streamlit
- pandas
- numpy
- scikit-learn
- requests

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🚀 Deployment

FOODIE AI can be deployed using Streamlit Community Cloud.

### Deployment Steps

1. Upload the project to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the FOODIE AI repository.
5. Select the `app.py` main file.
6. Click Deploy.

Your application will receive a public URL that you can share with others.

---

## 🎯 Project Objectives

- Build an interactive Indian food discovery platform.
- Apply machine learning to food recommendations.
- Understand content-based filtering.
- Implement TF-IDF and cosine similarity.
- Develop a professional web application using Streamlit.
- Deploy a machine learning project online.

---

## 🔮 Future Enhancements

The following features can be added in future versions:

- Personalized food recommendations.
- Advanced food filtering.
- More accurate food images.
- Nutritional information.
- Calorie estimation.
- Regional cuisine exploration.
- User ratings and reviews.
- Improved recommendation algorithms.
- Chatbot-based food discovery.

---

## 👨‍💻 Author

**Omm Shree Nayak**

Machine Learning & Python Project

---

## ⭐ Support

If you find FOODIE AI interesting, consider giving the repository a star on GitHub.

### Discover India's Extraordinary Flavours with FOODIE AI! 🍛

**Discover • Explore • Enjoy**