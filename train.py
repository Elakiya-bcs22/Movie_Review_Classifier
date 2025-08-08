import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv("movie_reviews.csv")

# Encode sentiment
le = LabelEncoder()
y = le.fit_transform(df['sentiment'])  # Positive -> 1, Negative -> 0

# Vectorize text reviews
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['review'])

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model and encoders
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))
