import os
import urllib.request

def download_superstore_dataset():
    """
    Downloads the Sample Superstore dataset from GitHub
    and saves it to data/raw_superstore_sales.csv.
    """
    # Create the 'data/' directory if it doesn't exist yet
    os.makedirs('data', exist_ok=True)
    
    # URL of the standard Sample Superstore dataset on GitHub
    url = "https://raw.githubusercontent.com/sumit0072/Superstore-Data-Analysis/master/Sample%20-%20Superstore.csv"
    output_path = "data/raw_superstore_sales.csv"
    
    print(f"Downloading Sample Superstore dataset from:\n{url}\n")
    
    try:
        # We define headers to mimic a browser request.
        # This prevents security blockers on the server from rejecting the download.
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        
        # Open the connection and write the binary data to our file
        with urllib.request.urlopen(req) as response:
            with open(output_path, 'wb') as out_file:
                out_file.write(response.read())
        print(f"Success! Raw dataset saved to: {output_path}")
        
    except Exception as e:
        print(f"Error downloading the dataset: {e}")
        print("Please download 'Sample - Superstore.csv' manually and place it in the 'data/' directory.")

if __name__ == "__main__":
    download_superstore_dataset()
