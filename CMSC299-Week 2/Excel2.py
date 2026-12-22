# Example 2.19

# Install if necessary:
# pip install pandas openpyxl

import pandas

df = pandas.read_excel(
    'test.xlsx',
    sheet_name='Sheet1',
    engine='openpyxl'
)

print(df)