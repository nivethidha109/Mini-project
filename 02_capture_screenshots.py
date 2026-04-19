"""
STEP 2: Capture Screenshots
Save this as: 02_capture_screenshots.py
Run: python 02_capture_screenshots.py
"""

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import time
from PIL import Image
import hashlib

print("\n" + "="*60)
print("STEP 2: TAKING SCREENSHOTS OF WEBSITES")
print("="*60 + "\n")

# ============================================
# SETUP BROWSER
# ============================================

print("🌐 Setting up automated browser...")

# Browser settings
options = Options()
options.add_argument('--headless')  # Don't show browser window
options.add_argument('--no-sandbox')
options.add_argument('--disable-dev-shm-usage')
options.add_argument('--window-size=1920,1080')

# Create browser
print("   Installing Chrome driver...")
driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=options
)
driver.set_page_load_timeout(30)

print("   ✓ Browser ready!\n")

# ============================================
# LOAD URLs
# ============================================

print("📂 Loading URLs from file...")
df = pd.read_csv('data/raw/collected_urls.csv')

# Take only 20 from each category for now (change this later)
phishing_df = df[df['label'] == 'phishing'].head(20)
legitimate_df = df[df['label'] == 'legitimate'].head(20)
urls_to_capture = pd.concat([phishing_df, legitimate_df])

print(f"   ✓ Will capture {len(urls_to_capture)} screenshots")
print(f"      - Phishing: {len(phishing_df)}")
print(f"      - Legitimate: {len(legitimate_df)}\n")

# ============================================
# CAPTURE SCREENSHOTS
# ============================================

print("📸 Starting screenshot capture...")
print("   (This takes about 1-2 minutes per website)\n")

results = []
total = len(urls_to_capture)

for index, row in urls_to_capture.iterrows():
    url = row['url']
    label = row['label']
    
    print(f"[{index+1}/{total}] {url[:50]}...")
    
    try:
        # Open website
        driver.get(url)
        time.sleep(3)  # Wait for page to load
        
        # Create filename
        url_hash = hashlib.md5(url.encode()).hexdigest()
        filename = f"data/screenshots/{label}/{url_hash}.png"
        
        # Take screenshot
        driver.save_screenshot(filename)
        
        # Resize to save space
        img = Image.open(filename)
        img = img.resize((1280, 720), Image.Resampling.LANCZOS)
        img.save(filename)
        
        print(f"      ✓ Saved: {filename}")
        
        results.append({
            'url': url,
            'label': label,
            'screenshot': filename,
            'status': 'success'
        })
        
    except Exception as e:
        print(f"      ✗ Failed: {str(e)[:50]}")
        results.append({
            'url': url,
            'label': label,
            'screenshot': None,
            'status': 'failed'
        })
    
    time.sleep(1)  # Pause between requests

# Close browser
driver.quit()

# ============================================
# SAVE RESULTS
# ============================================

print("\n💾 Saving results...")

results_df = pd.DataFrame(results)
results_df.to_csv('data/screenshots/capture_log.csv', index=False)

# Print summary
successful = len(results_df[results_df['status'] == 'success'])
failed = len(results_df[results_df['status'] == 'failed'])

print("\n" + "="*60)
print("CAPTURE SUMMARY:")
print("="*60)
print(f"Total attempted: {len(results_df)}")
print(f"Successful: {successful} ({successful/len(results_df)*100:.0f}%)")
print(f"Failed: {failed}")
print("="*60)

print("\n✅ STEP 2 COMPLETE!")
print("📌 Next step: Run python 03_train_model.py\n")