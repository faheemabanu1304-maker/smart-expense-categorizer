#load the saved model and vectorizer and make prediction
import joblib
model=joblib.load("models/expense_model.pkl")
vectorizer=joblib.load("models/tfidf_vectorizer.pkl")
def predict_expense(description):
    text_features=vectorizer.transform([description])
    prediction=model.predict(text_features)
    return prediction[0]
if __name__=="__main__":
     test_expense=["ordered chicken biryani",
        "Uber ride to college",
        "Electricity bill payment",
        "Netflix subscription",
        "Bought new shoes",
        "Petrol for my car",
        "Pizza delivery"
     ]
     for expense in test_expense:
          result=predict_expense(expense)
          print(f"Expense: {expense}")
          print(f"predicted category: {result}")
          print("-" * 35)
