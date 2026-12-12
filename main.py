
# =====================================================
# INDIAN FOOD RECOMMENDATION SYSTEM
# Content-Based Filtering using TF-IDF and Cosine Similarity
# =====================================================


# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 2: LOAD DATASET

df = pd.read_csv("dataset/indian_food.csv")

print("\n========== DATASET OVERVIEW ==========")

print("\nFirst Five Rows:")
print(df.head())

print("\nOriginal Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())


# STEP 3: DATA INSPECTION

print("\n========== DATA INSPECTION ==========")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nDuplicate Food Names:", df['name'].duplicated().sum())

print("\nDiet Categories:")
print(df['diet'].unique())

print("\nCourse Categories:")
print(df['course'].unique())

print("\nRegion Categories:")
print(df['region'].unique())


# STEP 4: DATA CLEANING

print("\n========== DATA CLEANING ==========")

# Remove duplicate rows
df = df.drop_duplicates()

# Remove duplicate food names
df = df.drop_duplicates(subset=['name'])

# Handle missing values
df['region'] = df['region'].fillna('Unknown')

# Replace unavailable values
df['region'] = df['region'].replace('-1', 'Unknown')
df['flavor_profile'] = df['flavor_profile'].replace('-1', 'Unknown')

# Replace unavailable cooking times
df['prep_time'] = df['prep_time'].replace(-1, np.nan)
df['cook_time'] = df['cook_time'].replace(-1, np.nan)

# Clean text columns
text_columns = [
    'name',
    'ingredients',
    'diet',
    'flavor_profile',
    'course',
    'state',
    'region'
]

for col in text_columns:
    df[col] = df[col].fillna('').astype(str).str.strip()

print("Data cleaning completed!")

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# STEP 5: EXPLORATORY DATA ANALYSIS (EDA)

print("\n========== EXPLORATORY DATA ANALYSIS ==========")


# 5.1 Diet Distribution

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='diet')

plt.title("Vegetarian vs Non-Vegetarian Dishes")
plt.xlabel("Diet Type")
plt.ylabel("Number of Dishes")

plt.tight_layout()
plt.show()


# 5.2 Course Distribution

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='course')

plt.title("Food Course Distribution")
plt.xlabel("Course")
plt.ylabel("Number of Dishes")

plt.tight_layout()
plt.show()


# 5.3 Region Distribution

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x='region')

plt.title("Indian Food Distribution by Region")
plt.xlabel("Region")
plt.ylabel("Number of Dishes")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# 5.4 Preparation Time Distribution

plt.figure(figsize=(8, 5))
sns.histplot(df['prep_time'].dropna(), bins=20, kde=True)

plt.title("Preparation Time Distribution")
plt.xlabel("Preparation Time (Minutes)")
plt.ylabel("Number of Dishes")

plt.tight_layout()
plt.show()


# 5.5 Cooking Time Distribution

plt.figure(figsize=(8, 5))
sns.histplot(df['cook_time'].dropna(), bins=20, kde=True)

plt.title("Cooking Time Distribution")
plt.xlabel("Cooking Time (Minutes)")
plt.ylabel("Number of Dishes")

plt.tight_layout()
plt.show()


# STEP 6: INGREDIENT TEXT PREPROCESSING

print("\n========== INGREDIENT TEXT PREPROCESSING ==========")


def clean_ingredients(text):

    text = str(text).lower()

    # Remove special characters
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# Apply ingredient cleaning
df['cleaned_ingredients'] = df['ingredients'].apply(clean_ingredients)

print("Ingredient preprocessing completed!")

print("\nOriginal vs Cleaned Ingredients:")

for i in range(min(5, len(df))):

    print("\nFood:", df['name'].iloc[i])

    print("Original:", df['ingredients'].iloc[i])

    print("Cleaned:", df['cleaned_ingredients'].iloc[i])


# STEP 7: TF-IDF VECTORIZATION

print("\n========== TF-IDF VECTORIZATION ==========")

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(df['cleaned_ingredients'])

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)


# STEP 8: COSINE SIMILARITY

print("\n========== COSINE SIMILARITY ==========")

similarity_matrix = cosine_similarity(tfidf_matrix)

print("Similarity Matrix Shape:", similarity_matrix.shape)


# STEP 9: FOOD RECOMMENDATION FUNCTION

print("\n========== FOOD RECOMMENDATION SYSTEM ==========")


def recommend_food(food_name, top_n=5):

    # Ignore uppercase/lowercase differences and extra spaces
    matching_foods = df[
        df['name'].str.strip().str.casefold()
        == food_name.strip().casefold()
    ]

    if matching_foods.empty:

        print(f"\n'{food_name}' was not found in the dataset.")

        print("\nAvailable food names:")

        print(df['name'].sort_values().to_string(index=False))

        return

    # Get food index
    food_index = matching_foods.index[0]

    # Get similarity scores
    similarity_scores = list(
        enumerate(similarity_matrix[food_index])
    )

    # Sort by similarity
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Exclude selected food itself
    similarity_scores = [
        item for item in similarity_scores
        if item[0] != food_index
    ]

    # Select top recommendations
    similarity_scores = similarity_scores[:top_n]

    print(f"\nRecommended foods similar to {food_name}:")

    for index, score in similarity_scores:

        recommended_food = df.loc[index, 'name']

        print(
            f"{recommended_food} - Similarity Score: {score:.2f}"
        )


# STEP 10: DISPLAY AVAILABLE FOOD NAMES

print("\n========== AVAILABLE FOOD ITEMS ==========")

print(df['name'].sort_values().to_string(index=False))


# STEP 11: TEST RECOMMENDATION SYSTEM

print("\n========== TEST YOUR RECOMMENDATION SYSTEM ==========")

# Replace this with any exact food name from the dataset
recommend_food("Aloo Gobi", top_n=5)


print("\n========== PROJECT EXECUTION COMPLETED ==========")
