import pandas as pd

# Load the CSV files (change from read_excel to read_csv)
true_df = pd.read_csv('true.csv')      # Use .csv extension
fake_df = pd.read_csv('fake.csv')      # Use .csv extension

print("=" * 50)
print("TRUE NEWS DATA")
print("=" * 50)
print(f"Shape: {true_df.shape}")
print(f"Columns: {true_df.columns.tolist()}")
print("\nFirst 5 rows:")
print(true_df.head())

print("\n" + "=" * 50)
print("FAKE NEWS DATA")
print("=" * 50)
print(f"Shape: {fake_df.shape}")
print(f"Columns: {fake_df.columns.tolist()}")
print("\nFirst 5 rows:")
print(fake_df.head())

# Check for missing values
print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)
print(f"True news missing: {true_df.isnull().sum().sum()}")
print(f"Fake news missing: {fake_df.isnull().sum().sum()}")

# Show data types
print("\n" + "=" * 50)
print("DATA TYPES")
print("=" * 50)
print("True news data types:")
print(true_df.dtypes)
print("\nFake news data types:")
print(fake_df.dtypes)