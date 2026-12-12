# Step 3: download Google's real carbon data for cloud regions
import os
import urllib.request
import pandas as pd

# Google's public file (2024): one row per cloud region
URL = ("https://raw.githubusercontent.com/GoogleCloudPlatform/region-carbon-info/"
       "main/data/yearly/2024.csv")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "gcp_region_carbon_2024.csv")

# the 5 regions we'll schedule jobs across
OUR_REGIONS = [
    "us-east4",     # Northern Virginia
    "us-west1",     # Oregon
    "us-central1",  # Iowa
    "us-south1",    # Dallas
    "us-east1",     # South Carolina
]

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if not os.path.exists(OUT):
        print("downloading carbon data...")
        urllib.request.urlretrieve(URL, OUT)

    df = pd.read_csv(OUT)
    ours = df[df["Google Cloud Region"].isin(OUR_REGIONS)]
    print(ours.to_string(index=False))