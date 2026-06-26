''' Exercise 1: Sales Summary-- dictionary,csv,json,excel
 1. Total revenue per product  name,rollno,age,-- key and value
 2. Best-selling month
 3. Average order value 
  
 '''
import pandas as pd
import numpy as np
# Generate sample data
#np.random.seed(42)
n = 500
df = pd.DataFrame({
    'date': pd.date_range('2024-01-01', periods=n, freq='D'),
    'product': np.random.choice(['Laptop', 'Phone', 'Tablet', 'Watch'], n),
    'quantity': np.random.randint(1, 10, n),
    'price': np.random.choice([999, 499, 349, 199], n)
})
print(df)

# Add Revenue column
# df['revenue'] = df['quantity'] * df['price']

# # 1. Total revenue per product
# revenue_by_product = df.groupby('product')['revenue'].sum().sort_values(ascending=False)
# print("Revenue by product:\n", revenue_by_product)

# # # 2. Best-selling month
# df['month'] = df['date'].dt.to_period('M')  
# best_month = df.groupby('month')['revenue'].sum().idxmax()
# print("\nBest month:", best_month)

# # # 3. Average order value

# avg_order = df['revenue'].mean()
# print(f"\nAvg order value: ${avg_order:.2f}")