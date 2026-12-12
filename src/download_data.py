# Downloads the Alibaba GPU cluster trace into data/raw/
import os
import urllib.request

# log of AI jobs that ran on Alibaba's GPU cluster
URL = ("https://raw.githubusercontent.com/alibaba/clusterdata/master/"
       "cluster-trace-gpu-v2023/csv/openb_pod_list_default.csv")

# Where to save it (data/raw/ next to the src folder)
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "openb_pod_list_default.csv")

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)  # make the folder if it's missing
    if not os.path.exists(OUT):                       # don't re-download if we have it
        print("downloading trace...")
        urllib.request.urlretrieve(URL, OUT)
    print("trace saved at", os.path.abspath(OUT))