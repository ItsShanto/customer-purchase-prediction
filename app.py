import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
st.title("Customer Purchase Prediction App")
df = pd.read_csv("online_shoppers_intention.csv")
X = df[['Administrative', 'Informational', 'ProductRelated',
        'BounceRates', 'ExitRates', 'PageValues']]
y = df['Revenue'].apply(lambda x: 1 if x else 0)
model = LogisticRegression(max_iter=1000)
model.fit(X, y)
st.subheader("Enter Customer Details")
administrative = st.number_input("Administrative Pages", min_value=0)
informational = st.number_input("Informational Pages", min_value=0)
productrelated = st.number_input("Product Related Pages", min_value=0)
bounce_rates = st.number_input("Bounce Rate", min_value=0.0, max_value=1.0)
exit_rates = st.number_input("Exit Rate", min_value=0.0, max_value=1.0)
page_values = st.number_input("Page Values", min_value=0.0)
if st.button("Predict Purchase"):
    input_data = [[administrative, informational, productrelated,
                   bounce_rates, exit_rates, page_values]]

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("✅ Customer is likely to make a purchase")
    else:
        st.error("❌ Customer is unlikely to make a purchase")