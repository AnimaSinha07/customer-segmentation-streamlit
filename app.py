import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon=" ",
    layout="wide"
)
# 2. TITLE
st.title(" Customer Segmentation Dashboard")
st.write(
    "RFM-Based Customer Segmentation using K-Means Clustering"
)
# 3. LOAD CUSTOMER DATA
customer_rfm = pd.read_csv(
    "customer_rfm.csv"
)
# 4. LOAD K-MEANS MODEL
kmeans_model = joblib.load(
    "kmeans_model.pkl"
)
# 5. LOAD SCALER
scaler = joblib.load(
    "scaler.pkl"
)
# 6. LOAD SEGMENT MAPPING
segment_mapping = joblib.load(
    "segment_mapping.pkl"
)
# 7. SUCCESS MESSAGE
st.success(
    "ML Model, Scaler and Segment Mapping loaded successfully!"
)
st.markdown("---")
# 8. CUSTOMER OVERVIE
st.header("Customer Overview")
total_customers = customer_rfm[
    "CustomerID"
].nunique()
total_revenue = customer_rfm[
    "Monetary"
].sum()
average_customer_value = customer_rfm[
    "Monetary"
].mean()
number_of_segments = customer_rfm[
    "Segment"
].nunique()
# 9. KPI CARDS
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        "Total Customers",
        f"{total_customers:,}"
    )
with col2:
    st.metric(
        "Total Customer Value",
        f"£{total_revenue:,.2f}"
    )
with col3:
    st.metric(
        "Average Customer Value",
        f"£{average_customer_value:,.2f}"
    )
with col4:
    st.metric(
        "Customer Segments",
        number_of_segments
    )
st.markdown("---")
# 10. SEGMENT DISTRIBUTION
st.header("Customer Segment Distribution")
segment_counts = (
    customer_rfm[
        "Segment"
    ].value_counts()
)
# 11. BAR CHART
st.subheader("Number of Customers in Each Segment")
st.bar_chart(
    segment_counts
)
# 12. PIE CHART
st.subheader(
    "Customer Segment Percentage"
)
fig, ax = plt.subplots()
ax.pie(
    segment_counts.values,
    labels=segment_counts.index,
    autopct="%1.1f%%"
)
ax.set_title(
    "Customer Segment Distribution"
)
st.pyplot(fig)
st.markdown("---")
# 13. NEW CUSTOMER PREDICTION
st.header(
    " Predict New Customer Segment"
)
st.write(
    "Enter the RFM values of a new customer."
)
# 14. INPUT FIELDS
col1, col2, col3 = st.columns(3)
with col1:
    recency_input = st.number_input(
        "Recency (Days)",
        min_value=0.0,
        value=30.0,
        step=1.0
    )
with col2:
    frequency_input = st.number_input(
        "Frequency (Number of Orders)",
        min_value=0.0,
        value=5.0,
        step=1.0
    )
with col3:
    monetary_input = st.number_input(
        "Monetary (Total Spending)",
        min_value=0.0,
        value=1000.0,
        step=100.0
    )
# 15. PREDICTION BUTTON
if st.button("Predict Customer Segment"):
    # 16. CREATE NEW CUSTOMER DATA
    new_customer = pd.DataFrame(

        [[
            recency_input,
            frequency_input,
            monetary_input
        ]],

        columns=[
            "Recency",
            "Frequency",
            "Monetary"
        ]
    )
    # ========================================================
    # 17. SCALE DATA
    # ========================================================

    scaled_customer = scaler.transform(
        new_customer
    )
    # ========================================================
    # 18. PREDICT CLUSTER
    # ========================================================
    predicted_cluster = (
        kmeans_model.predict(
            scaled_customer
        )[0]
    )
    # ========================================================
    # 19. MAP CLUSTER TO SEGMENT
    # ========================================================
    predicted_segment = (
        segment_mapping[
            predicted_cluster
        ]
    )
    # ========================================================
    # 20. DISPLAY RESULT
    # ========================================================
    st.markdown("---")
    st.subheader(
        " Prediction Result"
    )
    st.write(
        f"Predicted Cluster: "
        f"**{predicted_cluster}**"
    )
    st.success(
        f"Customer Segment: "
        f"**{predicted_segment}**"
    )
    # ========================================================
    # 21. MARKETING RECOMMENDATION
    # ========================================================

    st.subheader(
        "💡 Recommended Marketing Strategy"
    )
    # ========================================================
    # HIGH VALUE CUSTOMER
    # ========================================================
    if predicted_segment == (
        "VIP High Value Customers"
    ):
        st.write(
            """
            👑 VIP HIGH VALUE CUSTOMER STRATEGY

            • Provide premium loyalty programs

            • Offer exclusive discounts and rewards

            • Give early access to new products

            • Provide personalized recommendations

            • Focus strongly on customer retention
            """
        )

    # ========================================================
    # POTENTIAL LOYAL CUSTOMER
    # ========================================================

    elif predicted_segment == (
        "Potential Loyal Customers"
    ):

        st.write(
            """
            .  POTENTIAL LOYAL CUSTOMER STRATEGY

            • Encourage repeat purchases

            • Provide loyalty rewards

            • Offer personalized product recommendations

            • Introduce membership programs

            • Increase purchase frequency
            """
        )
    # ========================================================
    # NEW / PROMISING CUSTOMER
    # ========================================================
    elif predicted_segment == (
        "New / Promising Customers"
    ):
        st.write(
            """
            .  NEW / PROMISING CUSTOMER STRATEGY

            • Provide welcome offers

            • Encourage second purchase

            • Use personalized recommendations

            • Introduce loyalty programs

            • Build long-term customer relationships
            """
        )
    # ========================================================
    # AT RISK CUSTOMER
    # ========================================================

    elif predicted_segment == (
        "At Risk Customers"
    ):

        st.write(
            """
            . AT RISK CUSTOMER STRATEGY

            • Launch win-back campaigns

            • Offer personalized discounts

            • Send re-engagement emails

            • Provide special incentives

            • Identify reasons for customer inactivity
            """
        )


    # ========================================================
    # UNKNOWN SEGMENT
    # ========================================================

    else:

        st.info(
            "No marketing strategy is available "
            "for this customer segment."
        )


st.markdown("---")



# 22. CUSTOMER DATA


st.header(
    " Customer RFM Data"
)


st.dataframe(
    customer_rfm,
    width="stretch"
)



# 23. FOOTER


st.caption(
    "Customer Segmentation Project | "
    "RFM Analysis + K-Means Clustering + "
    "Streamlit Deployment"
)