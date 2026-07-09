import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 
# Page config (no emojis, no colourful custom theme)
st.set_page_config(page_title="Chocolate Sales Analysis", layout="wide")

# Title
st.title("Chocolate Sales 2025 - Analysis & Prediction")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("chocolate_sales_2025_dataset.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

# Sidebar navigation
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Go to",
    [
        "Case Study",
        "EDA & Visualization",
        "Machine Learning & Prediction",
        "Recommendations & Expansion Plan"
    ]
)

# 
# 1. CASE STUDY SECTION
if section == "Case Study":
    st.header("Case Study: Chocolate Sales 2025")
    st.markdown("""
    **Business Context**  
    A multinational confectionery company wants to understand the drivers of chocolate sales across different markets.
    The dataset contains transaction-level records from various countries, sales channels, and payment methods.
    
    **Key Questions**
    - Which brands and product types generate the highest revenue?
    - How do sales channels and payment methods affect revenue?
    - Is there a seasonal pattern in chocolate sales?
    - Can we build a model to predict revenue based on product and transaction attributes?
    
    **Data Description**
    - **Sale_ID**: Unique transaction identifier
    - **Date**: Date of sale
    - **Brand**: Chocolate brand (e.g., Cadbury, Lindt)
    - **Product_Type**: Type of product (Milk Chocolate, Dark Chocolate, etc.)
    - **Country**: Country where sale occurred
    - **Sales_Channel**: Channel (Supermarket, Online, Convenience Store, Specialty Store)
    - **Payment_Method**: Cash, Card, Digital Wallet
    - **Price_USD**: Unit price in USD
    - **Units_Sold**: Quantity sold
    - **Revenue_USD**: Total revenue (Price * Units)
    
    The following sections explore the data and build a predictive model.
    """)

# 
# 2. EDA & VISUALIZATION SECTION
elif section == "EDA & Visualization":
    st.header("Exploratory Data Analysis & Visualization")
    
    # Show raw data sample
    with st.expander("View Raw Data"):
        st.dataframe(df.head(20))
    
    # Basic info
    st.subheader("Dataset Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(df))
    col2.metric("Total Revenue (USD)", f"${df['Revenue_USD'].sum():,.2f}")
    col3.metric("Unique Brands", df['Brand'].nunique())
    
    # Missing values
    st.subheader("Missing Values")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        st.write("No missing values detected.")
    else:
        st.write(missing[missing > 0])
    
    # Descriptive statistics
    st.subheader("Numerical Features Statistics")
    st.dataframe(df.describe())
    
    # Visualizations
    st.subheader("Visualizations")
    viz_option = st.selectbox("Select a plot", 
                              ["Revenue by Brand", 
                               "Revenue by Product Type", 
                               "Revenue by Country", 
                               "Revenue by Sales Channel", 
                               "Revenue by Payment Method",
                               "Monthly Revenue Trend",
                               "Price Distribution",
                               "Correlation Heatmap"])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if viz_option == "Revenue by Brand":
        brand_rev = df.groupby('Brand')['Revenue_USD'].sum().sort_values(ascending=False)
        brand_rev.plot(kind='bar', ax=ax, color='skyblue')
        ax.set_title("Total Revenue by Brand")
        ax.set_ylabel("Revenue (USD)")
        ax.tick_params(axis='x', rotation=45)
        
    elif viz_option == "Revenue by Product Type":
        prod_rev = df.groupby('Product_Type')['Revenue_USD'].sum().sort_values(ascending=False)
        prod_rev.plot(kind='bar', ax=ax, color='lightgreen')
        ax.set_title("Total Revenue by Product Type")
        ax.set_ylabel("Revenue (USD)")
        ax.tick_params(axis='x', rotation=45)
        
    elif viz_option == "Revenue by Country":
        country_rev = df.groupby('Country')['Revenue_USD'].sum().sort_values(ascending=False)
        country_rev.plot(kind='bar', ax=ax, color='salmon')
        ax.set_title("Total Revenue by Country")
        ax.set_ylabel("Revenue (USD)")
        ax.tick_params(axis='x', rotation=45)
        
    elif viz_option == "Revenue by Sales Channel":
        ch_rev = df.groupby('Sales_Channel')['Revenue_USD'].sum().sort_values(ascending=False)
        ch_rev.plot(kind='bar', ax=ax, color='gold')
        ax.set_title("Total Revenue by Sales Channel")
        ax.set_ylabel("Revenue (USD)")
        
    elif viz_option == "Revenue by Payment Method":
        pay_rev = df.groupby('Payment_Method')['Revenue_USD'].sum().sort_values(ascending=False)
        pay_rev.plot(kind='bar', ax=ax, color='mediumpurple')
        ax.set_title("Total Revenue by Payment Method")
        ax.set_ylabel("Revenue (USD)")
        
    elif viz_option == "Monthly Revenue Trend":
        df_temp = df.copy()
        df_temp['Month'] = df_temp['Date'].dt.to_period('M').astype(str)
        monthly_rev = df_temp.groupby('Month')['Revenue_USD'].sum()
        monthly_rev.plot(kind='line', marker='o', ax=ax, color='teal')
        ax.set_title("Monthly Revenue Trend")
        ax.set_ylabel("Revenue (USD)")
        ax.tick_params(axis='x', rotation=45)
        
    elif viz_option == "Price Distribution":
        ax.hist(df['Price_USD'], bins=20, color='orange', edgecolor='black')
        ax.set_title("Distribution of Unit Price (USD)")
        ax.set_xlabel("Price (USD)")
        ax.set_ylabel("Frequency")
        
    elif viz_option == "Correlation Heatmap":
        # Select only numeric columns
        num_df = df.select_dtypes(include=[np.number])
        corr = num_df.corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
        ax.set_title("Correlation Matrix")
    
    st.pyplot(fig)

# 
# 3. MACHINE LEARNING & PREDICTION SECTION
elif section == "Machine Learning & Prediction":
    st.header("Machine Learning: Revenue Prediction")
    
    st.markdown("""
    Build a linear regression model to predict `Revenue_USD` based on transaction attributes.
    Categorical variables will be encoded, and numerical features scaled.
    """)
    
    # Prepare data
    model_df = df.drop(['Sale_ID', 'Date'], axis=1, errors='ignore')
    
    # Encode categorical features
    categorical_cols = ['Brand', 'Product_Type', 'Country', 'Sales_Channel', 'Payment_Method']
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        model_df[col] = le.fit_transform(model_df[col].astype(str))
        le_dict[col] = le
    
    # Features and target
    target_option = st.selectbox("Select target variable", ["Revenue_USD", "Price_USD", "Units_Sold"])
    # Determine sensible default features
    if target_option == "Revenue_USD":
        default_feats = ['Brand', 'Product_Type', 'Country', 'Sales_Channel', 'Payment_Method', 'Price_USD']
    elif target_option == "Price_USD":
        default_feats = ['Brand', 'Product_Type', 'Country', 'Sales_Channel', 'Payment_Method', 'Units_Sold']
    else:
        default_feats = ['Brand', 'Product_Type', 'Country', 'Sales_Channel', 'Payment_Method', 'Price_USD']
    
    feature_options = st.multiselect(
        "Select features for prediction",
        options=[c for c in model_df.columns if c != target_option],
        default=default_feats
    )
    
    if not feature_options:
        st.warning("Please select at least one feature.")
        st.stop()
    
    X = model_df[feature_options]
    y = model_df[target_option]
    
    # Train/test split
    test_size = st.slider("Test set size (%)", min_value=10, max_value=40, value=20, step=5) / 100
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Predictions and metrics
    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("R-squared", f"{r2:.3f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("MSE", f"{mse:.2f}")
    
    # Coefficients interpretation
    with st.expander("Model Coefficients"):
        coeff_df = pd.DataFrame({
            'Feature': feature_options,
            'Coefficient': model.coef_
        }).sort_values('Coefficient', key=abs, ascending=False)
        st.dataframe(coeff_df)
    
    # Prediction on new data
    st.subheader("Predict on New Input")
    st.markdown("Enter values for the selected features to get a prediction.")
    
    with st.form("prediction_form"):
        input_data = {}
        for feature in feature_options:
            if feature in categorical_cols:
                # Use the label encoder classes to provide a dropdown
                original_values = le_dict[feature].classes_
                selected = st.selectbox(f"{feature}", original_values)
                input_data[feature] = selected
            else:
                # Numerical feature
                default_val = float(df[feature].median()) if feature in df.columns else 0.0
                val = st.number_input(f"{feature}", value=default_val)
                input_data[feature] = val
        
        submitted = st.form_submit_button("Predict")
        
        if submitted:
            # Convert input to dataframe and encode
            input_df = pd.DataFrame([input_data])
            for col in categorical_cols:
                if col in input_df.columns:
                    input_df[col] = le_dict[col].transform(input_df[col].astype(str))
            # Ensure column order matches training
            input_df = input_df[feature_options]
            # Scale
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]
            st.success(f"Predicted {target_option}: {prediction:.2f}")

# 
# 4. RECOMMENDATIONS & EXPANSION PLAN SECTION
elif section == "Recommendations & Expansion Plan":
    st.header("Strategic Recommendations & Expansion Plan")
    st.markdown("Based on the 2025 sales data, the following insights drive our strategic recommendations and a phased expansion plan.")

    # Compute key metrics dynamically for the recommendations
    brand_revenue = df.groupby('Brand')['Revenue_USD'].sum().sort_values(ascending=False)
    product_revenue = df.groupby('Product_Type')['Revenue_USD'].sum().sort_values(ascending=False)
    country_revenue = df.groupby('Country')['Revenue_USD'].sum().sort_values(ascending=False)
    channel_revenue = df.groupby('Sales_Channel')['Revenue_USD'].sum().sort_values(ascending=False)
    payment_revenue = df.groupby('Payment_Method')['Revenue_USD'].sum().sort_values(ascending=False)

    top_brand = brand_revenue.index[0]
    top_product = product_revenue.index[0]
    top_country = country_revenue.index[0]
    top_channel = channel_revenue.index[0]
    top_payment = payment_revenue.index[0]

    # Average price and units per transaction
    avg_price = df['Price_USD'].mean()
    avg_units = df['Units_Sold'].mean()
    avg_revenue_per_txn = df['Revenue_USD'].mean()

    # Monthly revenue for seasonality
    df_temp = df.copy()
    df_temp['Month'] = df_temp['Date'].dt.month
    monthly_avg_rev = df_temp.groupby('Month')['Revenue_USD'].mean()
    peak_month = monthly_avg_rev.idxmax()
    peak_month_name = pd.to_datetime(f"2025-{peak_month}-01").strftime('%B')

    # Display key insights
    st.subheader("Key Data-Driven Insights")
    col1, col2, col3 = st.columns(3)
    col1.metric("Top Brand (Revenue)", top_brand)
    col2.metric("Top Product Type", top_product)
    col3.metric("Top Country", top_country)
    col1.metric("Leading Sales Channel", top_channel)
    col2.metric("Preferred Payment", top_payment)
    col3.metric("Peak Sales Month", peak_month_name)
    
    st.markdown("---")

    # Recommendations
    st.subheader("Tactical Recommendations")
    st.markdown(f"""
    1. **Focus on {top_brand} and {top_product}**  
       These categories drive the highest revenue. Increase marketing spend and shelf space for these products, especially in top-performing countries.

    2. **Optimize sales through {top_channel}**  
       {top_channel} generates the most revenue. Strengthen partnerships with major retailers if it's a physical channel, or enhance the online platform's user experience and digital marketing if it's Online.

    3. **Leverage {top_payment} as the preferred payment method**  
       Ensure seamless integration and possibly offer small discounts/incentives for using this method to further boost conversion rates.

    4. **Pricing strategy refinement**  
       The average unit price is ${avg_price:.2f} and average units per transaction is {avg_units:.1f}. Consider testing small price increases on premium products (like Truffles, Chocolate Boxes) in countries with higher willingness to pay, while bundling lower-priced items (like Chocolate Bars) to increase units per sale.

    5. **Seasonal inventory planning**  
       Sales peak in {peak_month_name}. Align inventory, staffing, and promotional campaigns to capitalize on this seasonal uplift. Conversely, during low months (e.g., January/February in many markets), run loyalty programs or targeted discounts to smooth revenue.

    6. **Promote underperforming products strategically**  
       Products with lower revenue should not be ignored. Bundle them with best-sellers or feature them in cross-sell offers, especially in countries where they already show some traction.
    """)

    st.markdown("---")

    # Expansion Plan
    st.subheader("Phased Expansion Plan")
    st.markdown("""
    Based on the revenue by country and sales channel analysis, we propose the following phased expansion to maximize growth.

    **Phase 1: Consolidate and Optimize (Next 6 Months)**
    - Strengthen presence in **top-3 countries** (by revenue). Open additional points-of-sale in under-served high-revenue regions.
    - Launch a targeted digital campaign in these countries, focusing on the top product type and brand.
    - Pilot a "subscription box" or "monthly chocolate club" through the Online channel to increase recurring revenue.

    **Phase 2: Channel Expansion (Months 7-12)**
    - Expand into **online-only markets** where physical presence is weak but demand signals exist (high average order value in Online channel, even if total revenue is lower).
    - Introduce **Specialty Store** partnerships for premium products (Truffles, Chocolate Boxes) in countries where this channel is underutilized.
    - Invest in **Digital Wallet** integration and promotion in countries where it is not yet dominant but showing growth.

    **Phase 3: New Market Entry (Year 2)**
    - Identify **adjacent countries** with similar consumer profiles to the current top performer. Use the predictive model to estimate potential revenue based on planned product mix and pricing.
    - Launch with a focused portfolio: the top brand, top 2 product types, and the leading payment method.
    - Implement a phased marketing rollout, starting with online sales to test demand before committing to physical distribution.

    **Performance Tracking**
    - Use the Revenue Prediction model (from the ML section) to forecast monthly revenue by adjusting product mix and pricing scenarios.
    - Monitor key KPIs: revenue per country, units sold per channel, and average transaction value.
    - Review the expansion plan quarterly and adapt based on real-world sales data.
    """)

