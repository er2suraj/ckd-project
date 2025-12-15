
"""Try to download the Chronic Kidney Disease dataset from UCI.
If the direct download fails, download the CSV manually and place it in data/ckd.csv
"""
import os
import urllib.request
urls = [
    # Common UCI ML repository locations (may change). If these fail, download manually from UCI or Kaggle.
    'https://archive.ics.uci.edu/ml/machine-learning-databases/00336/Chronic_Kidney_Disease.csv',
    'https://archive.ics.uci.edu/ml/machine-learning-databases/00336/chronic_kidney_disease_full.csv'
]

os.makedirs('data', exist_ok=True)

for u in urls:
    try:
        print(f"Attempting download: {u}")
        urllib.request.urlretrieve(u, 'data/ckd.csv')
        print('Downloaded to data/ckd.csv')
        break
    except Exception as e:
        print('Failed:', e)
else:
    print('All attempts failed. Please download the CKD dataset manually and place it at data/ckd.csv')
