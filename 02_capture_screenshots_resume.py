from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import time
from PIL import Image
import hashlib
import os

print("\n" + "="*60)
print("SCREENSHOT CAPTURER WITH RESUME")
print("="*60 + "\n")

def get_already_captured():
    already_captured = set()
    phishing_dir = 'data/screenshots/phishing'
    if os.path.exists(phishing_dir):
        for filename in os.listdir(phishing_dir):
            if filename.endswith('.png'):
                url_hash = filename.replace('.png', '')
                already_captured.add(url_hash)
    legitimate_dir = 'data/screenshots/legitimate'
    if os.path.exists(legitimate_dir):
        for filename in os.listdir(legitimate_dir):
            if filename.endswith('.png'):
                url_hash = filename.replace('.png', '')
                already_captured.add(url_hash)
    return already_captured

def setup_browser():
    print("Setting up browser...\n")
    options = Options()
    options.add_argument('--headless')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--window-size=1920,1080')
    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options
    )
    driver.set_page_load_timeout(30)
    return driver

print("Loading URLs...")
try:
    df = pd.read_csv('data/raw/collected_urls.csv')
except FileNotFoundError:
    print("ERROR: collected_urls.csv not found!")
    print("Run: python 01_collect_urls.py first")
    input("Press Enter to exit...")
    exit(1)

already_captured = get_already_captured()
print(f"Already captured: {len(already_captured)}")

def url_to_hash(url):
    return hashlib.md5(url.encode()).hexdigest()

df['url_hash'] = df['url'].apply(url_to_hash)
remaining_df = df[~df['url_hash'].isin(already_captured)]

print(f"Total URLs: {len(df)}")
print(f"Remaining: {len(remaining_df)}\n")

if len(remaining_df) == 0:
    print("ALL SCREENSHOTS CAPTURED!")
    input("Press Enter to exit...")
    exit(0)

phishing_remaining = remaining_df[remaining_df['label'] == 'phishing'].head(20)
legitimate_remaining = remaining_df[remaining_df['label'] == 'legitimate'].head(20)
urls_to_capture = pd.concat([phishing_remaining, legitimate_remaining])

print(f"Will capture {len(urls_to_capture)} screenshots:")
print(f"  Phishing: {len(phishing_remaining)}")
print(f"  Legitimate: {len(legitimate_remaining)}\n")

os.makedirs('data/screenshots/phishing', exist_ok=True)
os.makedirs('data/screenshots/legitimate', exist_ok=True)

driver = setup_browser()

results = []
success_count = 0
fail_count = 0

print("="*60)
print("STARTING CAPTURE (Ctrl+C to stop)")
print("="*60 + "\n")

try:
    for index, (idx, row) in enumerate(urls_to_capture.iterrows(), 1):
        url = row['url']
        label = row['label']
        url_hash = row['url_hash']
        
        print(f"[{index}/{len(urls_to_capture)}] {url[:50]}...")
        
        filename = f"data/screenshots/{label}/{url_hash}.png"
        if os.path.exists(filename):
            print(f"  Already exists, skipping\n")
            continue
        
        try:
            driver.get(url)
            time.sleep(3)
            driver.save_screenshot(filename)
            img = Image.open(filename)
            img = img.resize((1280, 720), Image.Resampling.LANCZOS)
            img.save(filename)
            
            print(f"  ✓ Success\n")
            success_count += 1
            
            results.append({
                'url': url,
                'label': label,
                'screenshot': filename,
                'status': 'success'
            })
            
        except Exception as e:
            print(f"  ✗ Failed: {str(e)[:50]}\n")
            fail_count += 1
            results.append({
                'url': url,
                'label': label,
                'screenshot': None,
                'status': 'failed',
                'error': str(e)
            })
        
        if index % 5 == 0:
            pd.DataFrame(results).to_csv('data/screenshots/progress_log.csv', index=False)
            print(f"Progress saved ({success_count} successful)\n")
        
        time.sleep(1)

except KeyboardInterrupt:
    print("\n\nSTOPPED BY USER")

finally:
    driver.quit()

if results:
    results_df = pd.DataFrame(results)
    log_file = 'data/screenshots/capture_log.csv'
    if os.path.exists(log_file):
        existing_df = pd.read_csv(log_file)
        combined_df = pd.concat([existing_df, results_df], ignore_index=True)
        combined_df.to_csv(log_file, index=False)
    else:
        results_df.to_csv(log_file, index=False)

print("\n" + "="*60)
print("SESSION SUMMARY")
print("="*60)
print(f"Attempted: {len(results)}")
print(f"Successful: {success_count}")
print(f"Failed: {fail_count}")
print("="*60)

total_captured = len(get_already_captured())
print(f"\nTotal captured: {total_captured}/{len(df)}")
print(f"Progress: {total_captured/len(df)*100:.1f}%")

if total_captured < len(df):
    print("\nTo resume: python 02_capture_screenshots_resume.py")
else:
    print("\nALL DONE! Next: python 03_train_model.py")

input("\nPress Enter to close...")