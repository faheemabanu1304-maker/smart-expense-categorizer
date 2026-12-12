import matplotlib.pyplot as plt
import pandas as pd
import os
from datetime import datetime
import streamlit as st
from Categorizer import predict_expense
st.set_page_config(
    page_title="Smart Expense Categorizer",
    page_icon="💰"
)
st.title("Smart Expense Categorizer")
st.write("Enter your Expense Details Below.")
description=st.text_input("Enter Description")
amount=st.number_input("Expense amount(₹)",min_value=0.0,step=10.0)
if st.button("Predict Category"):
    if description.strip() =="":
        st.warning("Please enter an expense description!")
    elif amount<=0:
        st.warning("Please enter a valid amount!")
    else:
        category=predict_expense(description)
        st.success("Expense Category Predicted!")
        st.write("Description:",description)
        st.write("Amount: ₹",amount)

        st.write("Predicted Category:",category)
        #creating transaction detail
        transaction={
            "date":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "description":description,
            "amount":amount,
            "category":category
        }
        os.makedirs("data",exist_ok=True)
        file_path="data/expenses.csv"
        new_data=pd.DataFrame([transaction])

        if os.path.exists(file_path):
            new_data.to_csv(
                file_path,mode="a",header=False,index=False
            )
        else:
            new_data.to_csv(
                file_path,index=False
            )
        st.success("Transaction saved successfully!")
#expense dashboard
st.header("Expense Dashboard")
file_path="data/expenses.csv"
if os.path.exists(file_path):
    expenses=pd.read_csv(file_path)
    if not expenses.empty:
        total_spending=expenses["amount"].sum()
        total_transactions=len(expenses)
        col1,col2=st.columns(2)
        col1.metric("Total Spending",f"₹{total_spending:.2f}")
        col2.metric("Total Transactions",total_transactions)
        category_spending=expenses.groupby("category")["amount"].sum()
        col3,col4=st.columns(2)
        with col3:
            st.subheader("category-wise spending")
            st.dataframe(category_spending)
        with col4:
            st.subheader("spending visualization")
            fig,ax=plt.subplots()
            fig.patch.set_facecolor("#A9ADB6")
            ax.set_facecolor("#0E1117")
            ax.pie(
                category_spending,
                labels=category_spending.index,
                autopct="%1.1f%%",
                startangle=90
            )
            ax.set_title("category-wise Spending")
            st.pyplot(fig)
            plt.close(fig)
        st.subheader("Download Expense Report")
        csv_data=expenses.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="expenses_report.csv",
            mime="text/csv"
        )
    else:
        st.info("No transactions available yet.")
else:
    st.info("NO expenses record yet.")