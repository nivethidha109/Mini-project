"""
STEP 1: Collect Website URLs
Save this file as: 01_collect_urls.py
Then run it by typing: python 01_collect_urls.py
"""

import requests
import pandas as pd
from datetime import datetime

print("\n" + "="*60)
print("STEP 1: COLLECTING WEBSITE URLs")
print("="*60 + "\n")

# ============================================
# COLLECT PHISHING URLs
# ============================================

print("📥 [1/3] Collecting phishing URLs from OpenPhish...")
print("    (This is a free database of known phishing websites)")

try:
    # Get phishing URLs from OpenPhish
    response = requests.get("https://openphish.com/feed.txt", timeout=30)
    phishing_urls = response.text.strip().split('\n')
    
    # Take first 100 URLs (you can change this number)
    phishing_urls = [url for url in phishing_urls[:100] if url]
    
    print(f"    ✓ Got {len(phishing_urls)} phishing URLs")
    
except Exception as e:
    print(f"    ✗ Error: {e}")
    phishing_urls = []

# ============================================
# CREATE LIST OF REAL WEBSITES
# ============================================

print("\n📝 [2/3] Creating list of legitimate websites...")
print("    (These are real, trusted company websites)")

# List of real websites
legitimate_websites = [
    "https://www.paypal.com",
    "https://www.amazon.com",
    "https://www.google.com",
    "https://www.facebook.com",
    "https://www.microsoft.com",
    "https://www.apple.com",
    "https://www.netflix.com",
    "https://www.instagram.com",
    "https://www.linkedin.com",
    "https://www.twitter.com",
    "https://www.chase.com",
    "https://www.bankofamerica.com",
    "https://www.wellsfargo.com",
    "https://www.ebay.com",
    "https://www.walmart.com"
]

# Add login pages too (phishers often fake login pages)
all_legitimate = []
for website in legitimate_websites:
    all_legitimate.append(website)  # Main page
    all_legitimate.append(website + "/login")  # Login page

print(f"    ✓ Created {len(all_legitimate)} legitimate URLs")

# ============================================
# COMBINE AND SAVE
# ============================================

print("\n💾 [3/3] Saving all URLs to file...")

# Create a list of all data
all_data = []

# Add phishing URLs
for url in phishing_urls:
    all_data.append({
        'url': url,
        'label': 'phishing',
        'date': datetime.now().strftime('%Y-%m-%d')
    })

# Add legitimate URLs
for url in all_legitimate:
    all_data.append({
        'url': url,
        'label': 'legitimate',
        'date': datetime.now().strftime('%Y-%m-%d')
    })

# Convert to DataFrame (like an Excel sheet)
df = pd.DataFrame(all_data)

# Remove duplicates
df = df.drop_duplicates(subset=['url'])

# Save to CSV file
filename = 'data/raw/collected_urls.csv'
df.to_csv(filename, index=False)

# Print summary
print(f"    ✓ Saved to: {filename}")
print("\n" + "="*60)
print("SUMMARY:")
print("="*60)
print(f"Total URLs collected: {len(df)}")
print(f"Phishing URLs: {len(df[df['label']=='phishing'])}")
print(f"Legitimate URLs: {len(df[df['label']=='legitimate'])}")
print("="*60)

print("\n✅ STEP 1 COMPLETE!")
print("📌 Next step: Run python 02_capture_screenshots.py\n")