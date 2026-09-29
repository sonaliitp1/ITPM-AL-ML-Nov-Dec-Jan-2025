# Install first:
# pip install pandas mlxtend

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# 1. Create transactions
transactions = [
    ["Milk", "Bread"],
    ["Milk", "Bread", "Butter"],
    ["Bread", "Butter"],
    ["Milk", "Bread", "Butter"],
    ["Milk", "Bread"]
]

# 2. Convert transactions into DataFrame
te = TransactionEncoder()
data = te.fit(transactions).transform(transactions)

df = pd.DataFrame(data, columns=te.columns_)

print("Transaction Data:")
print(df)

# 3. Find frequent itemsets
frequent_items = apriori(
    df,
    min_support=0.4,
    use_colnames=True
)

print("\nFrequent Itemsets:")
print(frequent_items)

# 4. Generate association rules
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.6
)

# 5. Display useful columns
print("\nAssociation Rules:")
print(rules[[
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift"
]])