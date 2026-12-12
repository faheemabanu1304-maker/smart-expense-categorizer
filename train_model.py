import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

#data preprocessing
import pandas as pd
df=pd.read_csv("expense_dataset.csv")
print("first 5 rows:")
print(df.head())
print("\ndataset information:")
print(df.info())
print("\ndataset shape:")
print(df.shape)
print("\nMissing values:")
print(df.isnull().sum())
print("\nduplicate rows:")
print(df.duplicated().sum())
print("\nCategory distribution:")
print(df["category"].value_counts())
df=df.dropna(subset=["description","category"])
df["description"]=df["description"].str.lower()
df["description"]=df["description"].str.strip()
df=df.drop_duplicates()
print("\ncleaned dataset:")
print(df.head())
print("\nFinal dataset shape:")
print(df.shape)

#adding TF-IDF code
x=df["description"]
y=df["category"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
vectorizer=TfidfVectorizer()
x_train_tfidf=vectorizer.fit_transform(x_train)
x_test_tfidf=vectorizer.transform(x_test)
print("\nTraining data shape:",x_train_tfidf.shape)
print("\nTesting data shape:",x_test_tfidf.shape)
print("simple vocabulary:",vectorizer.get_feature_names_out()[:15])

#addinng logistic regression to train the model
model=LogisticRegression(max_iter=1000)
model.fit(x_train_tfidf,y_train)
print("\n model training completed")
y_pred=model.predict(x_test_tfidf)
accuracy=accuracy_score(y_test,y_pred)
print("\n model accuracy:",accuracy)
print("\nClassification report:",classification_report(y_test,y_pred))
print("\nConfusion matrix:",confusion_matrix(y_test,y_pred))

#using joblib to save my model
final_vectorizer=TfidfVectorizer()
x_all_tfidf=final_vectorizer.fit_transform(x)
final_model=LogisticRegression(max_iter=1000)
final_model.fit(x_all_tfidf,y)
os.makedirs("models",exist_ok=True)
joblib.dump(final_model,"models/expense_model.pkl")
joblib.dump(final_vectorizer,"models/tfidf_vectorizer.pkl")
print("\nfinal model and vectorizer is saved successfully!")