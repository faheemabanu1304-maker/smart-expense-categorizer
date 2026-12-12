Smart Expense Categorizer


About This Project

Smart Expense Categorizer is a Machine Learning web application that automatically classifies daily expense descriptions into five categories (Food, Travel, Bills, Entertainment, and Shopping) and visualizes spending patterns on an interactive dashboard.
• What I Built: I created a custom 100-row expense dataset, built the text preprocessing and TF-IDF + Logistic Regression training pipeline, developed the prediction module (Categorizer.py), and built the Streamlit web app (app.py) with persistent CSV storage and pie-chart analytics.
• Hardest Problem Solved: Preventing model overfitting on a small 100-row text dataset by using stratified train-test splitting and cleaning duplicate/noisy descriptions so the classifier generalizes well to unseen inputs.
• What I Would Improve Next: Expand the dataset to 1,000+ real-world UPI/bank transaction descriptions and add a prediction confidence threshold so low-confidence inputs default to an "Others" category instead of guessing.

Model Evaluation & Failure Analysis

The model was evaluated on an 80/20 stratified train-test split (20 test samples) and achieved 85% accuracy. Below is a sample evaluation table showing where the model succeeds and where it fails:

Expense Input	      Expected Category  	Predicted Category	Status	Reason for Success / Failure
"Ordered chicken biryani"   Food	           Food	           ✅ Right	    "biryani" and "ordered" have strong positive TF-IDF weights for Food.
"Uber ride to college"     Travel	        Travel	           ✅ Right	     "uber" and "ride" clearly match Travel training samples.
"Electricity bill payment"  Bills	        Bills	           ✅ Right	     Exact keyword overlap with utility bill descriptions in training data.
"Paid Rs 500 via GPay"   Bills / Others	  Travel	           ❌ Wrong	      Out-of-vocabulary token ("gpay"), causing fallback to default class bias.
"Apple store purchase"     Shopping	         Food	           ❌ Wrong	       Ambiguous word ("apple") not present in training vocabulary; lacks device context.

Where It Fails & Why: Because TF-IDF relies on exact word frequencies from a 100-sample vocabulary, unseen brand names, UPI handles, or ambiguous words without surrounding context result in misclassifications.

AI Tools Used

• ChatGPT: Used for guidance on structuring the Streamlit application, debugging Pandas CSV appending logic, and organizing project documentation.

Features

• Automatic expense category prediction using Machine Learning.
• Five supported categories: Food, Travel, Bills, Entertainment, and Shopping.
• Persistent transaction logging in a local CSV file (data/expenses.csv).
• Interactive dashboard showing total spending, total transactions, category-wise breakdown, and a pie chart visualization.
• One-click CSV expense report download.

Technologies Used

• Python
• Pandas
• Scikit-learn (TF-IDF Vectorization & Logistic Regression)
• Streamlit
• Matplotlib
• Joblib

How to Run the Project

1. Clone or download this repository and open the folder in VS Code.
2. Install the required libraries:
      pip install -r requirements.txt
      
3. (Optional) Run the model training script to regenerate the .pkl model files:
   python <your_training_file_name>.py

4. Launch the Streamlit application:
   streamlit run app.py

5. Open the local URL (http://localhost:8501) displayed in your terminal.