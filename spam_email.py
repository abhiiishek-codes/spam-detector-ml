import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("sms.tsv", sep = "\t", header = None, names = ["label","message"])
X = df["message"]
y = df["label"]
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)
X_train,X_test,y_train,y_test = train_test_split(X_vectorized,y,test_size = None, random_state = 42)
model = MultinomialNB()
model.fit(X_train,y_train)
user_input = input("Enter a text :")
user_input_vectorized = vectorizer.transform([user_input])
prediction = model.predict(user_input_vectorized)
print(prediction)
