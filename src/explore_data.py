import os
import pandas as pd

# find the file we downloaded in Step 1
path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "openb_pod_list_default.csv")
df = pd.read_csv(path)

# how big is it? (rows, columns)
print("rows, columns:", df.shape)

# what are the columns called?
print("\ncolumns:", list(df.columns))

# the first 5 rows, so we can see real examples
print("\nfirst 5 rows:")
print(df.head())

# how many GPUs does each job ask for?
# (a "pod" is just one job. 0 means it only uses CPU, no GPU)
print("\njobs by number of GPUs requested:")
print(df["num_gpu"].value_counts().sort_index())

# how long do jobs run? times in the file are in seconds
df["hours"] = (df["deletion_time"] - df["creation_time"]) / 3600
print("\njob length in hours (summary):")
print(df["hours"].describe())