import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

from preprocessing import clean_text

fake = pd.read_csv("data/raw/Fake.csv")
real = pd.read_csv("data/raw/True.csv")

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real]).sample(frac=1).reset_index(drop=True)

df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
df["content"] = df["content"].apply(clean_text)

x = df["content"]
y = df["label"]

x_train, x_test, y_train, y_test = train_test_split(
    x,y, test_size=0.2, random_state=42
) 

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000)),
    ("model", LogisticRegression(max_iter=1000))
])

pipeline.fit(x_train, y_train)

y_pred = pipeline.predict(x_test)

print("\nRelatório:\n")
print(classification_report(y_test, y_pred))

joblib.dump(pipeline, "models/model.pkl")

print("\nModelo salvo com sucesso!")