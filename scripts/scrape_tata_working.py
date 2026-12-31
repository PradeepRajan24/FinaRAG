#!/usr/bin/env python3
"""
TATA MOTORS WORKING SCRAPER - Based on successful test script
Get ALL press releases per year (no sales filter), then filter and download
"""

import asyncio
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from pathlib import Path
import json
import re
import requests
from datetime import datetime

OUTPUT_DIR = Path('data/tata_working')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def sanitize_filename(filename):
    """Sanitize filename for safe storage."""
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    if len(filename) > 200:
        filename = filename[:200]
    return filename

def download_pdf(url, output_path):
    """Download PDF from URL."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        return True
    except Exception as e:
        return False

async def scrape_year(page, year, base_url):
    """Scrape all press releases for a year - EXACT COPY OF WORKING TEST SCRIPT."""
    
    print(f"\n{'='*80}")
    print(f"📅 SCRAPING YEAR: {year}")
    print(f"{'='*80}")
    
    # Go back to base URL
    await page.goto(base_url, wait_until='domcontentloaded', timeout=60000)
    await page.wait_for_timeout(3000)
    
    # Select year from dropdown
    try:
        await page.evaluate(f"""
            () => {{
                const selects = document.querySelectorAll('select');
                for (const select of selects) {{
                    const options = select.querySelectorAll('option');
                    for (const option of options) {{
                        if (option.textContent.includes('{year}')) {{
                            select.value = option.value;
                            select.dispatchEvent(new Event('change', {{ bubbles: true }}));
                            return true;
                        }}
                    }}
                }}
                return false;
            }}
        """)
        await page.wait_for_timeout(3000)
        print(f"  ✅ Selected year {year}")
    except:
        print(f"  ❌ Could not select year {year}")
        return []
    
    # DON'T apply sales filter - get ALL press releases
    
    # Scroll
    for i in range(30):
        await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
        await page.wait_for_timeout(150)
    
    # Click Load More aggressively
    load_more_count = 0
    for attempt in range(100):
        try:
            clicked = False
            
            await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
            await page.wait_for_timeout(500)
            
            load_more_selectors = [
                'button:has-text("Load more")',
                'a:has-text("Load more")',
                '.load-more'
            ]
            
            for selector in load_more_selectors:
                try:
                    elements = await page.query_selector_all(selector)
                    for element in elements:
                        if await element.is_visible():
                            await element.click()
                            await page.wait_for_timeout(1500)
                            load_more_count += 1
                            clicked = True
                            if load_more_count % 10 == 0:
                                print(f"  ✅ Load More #{load_more_count}")
                            break
                    if clicked:
                        break
                except:
                    continue
            
            if not clicked:
                # Try 3 more times before giving up
                if attempt > 3:
                    break
                await page.wait_for_timeout(1000)
                
        except:
            break
    
    print(f"📊 Clicked Load More {load_more_count} times")
    
    # Extract ALL press releases
    content = await page.content()
    soup = BeautifulSoup(content, 'html.parser')
    all_links = soup.find_all('a', href=True)
    
    press_releases = []
    for link in all_links:
        text = link.get_text(strip=True)
        href = link.get('href', '')
        
        if not text or not href or len(text) < 20:
            continue
        
        if '/press-releases/' in href or '/press-release/' in href:
            if href.startswith('/'):
                href = 'https://www.tatamotors.com' + href
            
            press_releases.append({
                'title': text[:100],
                'url': href,
                'year': year
            })
    
    # Remove duplicates
    unique_prs = list({item['url']: item for item in press_releases}.values())
    
    print(f"📈 Total press releases for {year}: {len(unique_prs)}")
    
    # Count sales-related
    sales_keywords = ['sales', 'registered', 'wholesales', 'volumes', 'units', 'production']
    sales_prs = [pr for pr in unique_prs if any(kw in pr['title'].lower() for kw in sales_keywords)]
    
    print(f"📊 Sales-related press releases: {len(sales_prs)}")
    
    # Show first few sales PRs
    for i, pr in enumerate(sales_prs[:3], 1):
        print(f"  {i}. {pr['title'][:70]}...")
    if len(sales_prs) > 3:
        print(f"  ... and {len(sales_prs) - 3} more")
    
    return sales_prs  # Return only sales-related PRs

async def download_files(releases):
    """Download PDFs from press releases."""
    
    print(f"\n{'='*80}")
    print(f"📥 DOWNLOADING {len(releases)} FILES")
    print(f"{'='*80}")
    
    pdfs_downloaded = 0
    texts_saved = 0
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        )
        page = await context.new_page()
        
        try:
            for i, release in enumerate(releases, 1):
                year = release.get('year', 'unknown')
                print(f"\n[{i}/{len(releases)}] {release['title'][:70]}...")
                
                filename = f"{year}_{i:03d}_{sanitize_filename(release['title'])}.pdf"
                pdf_path = OUTPUT_DIR / filename
                txt_path = pdf_path.with_suffix('.txt')
                
                if pdf_path.exists() or txt_path.exists():
                    print(f"  ⏭️  Already exists")
                    if pdf_path.exists():
                        pdfs_downloaded += 1
                    else:
                        texts_saved += 1
                    continue
                
                try:
                    await page.goto(release['url'], wait_until='domcontentloaded', timeout=20000)
                    await page.wait_for_timeout(2000)
                    
                    pdf_found = False
                    pdf_links = await page.query_selector_all('a[href*=".pdf"]')
                    for pdf_link in pdf_links:
                        try:
                            pdf_href = await pdf_link.get_attribute('href')
                            if pdf_href:
                                if pdf_href.startswith('/'):
                                    pdf_href = 'https://www.tatamotors.com' + pdf_href
                                
                                if download_pdf(pdf_href, pdf_path):
                                    print(f"  ✅ Downloaded PDF")
                                    pdfs_downloaded += 1
                                    pdf_found = True
                                    break
                        except:
                            continue
                    
                    if not pdf_found:
                        try:
                            content = await page.content()
                            soup = BeautifulSoup(content, 'html.parser')
                            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_='content')
                            
                            if main_content:
                                text_content = main_content.get_text(strip=True, separator='\n')
                                if len(text_content) > 100:
                                    txt_path.write_text(text_content, encoding='utf-8')
                                    print(f"  📝 Saved as text")
                                    texts_saved += 1
                        except:
                            pass
                    
                except Exception as e:
                    print(f"  ❌ Error: {str(e)[:60]}")
                
                await page.wait_for_timeout(500)
        
        finally:
            await browser.close()
    
    return pdfs_downloaded, texts_saved

async def main():
    """Main function."""
    
    print("="*80)
    print("🚀 TATA MOTORS WORKING SCRAPER")
    print("="*80)
    
    base_url = 'https://www.tatamotors.com/newsroom/press-releases/'
    years = [2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015]
    
    all_releases = []
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            viewport={'width': 1920, 'height': 1080}
        )
        page = await context.new_page()
        
        try:
            print(f"🌐 Loading: {base_url}")
            await page.goto(base_url, wait_until='networkidle', timeout=60000)
            await page.wait_for_timeout(5000)
            
            for year in years:
                year_releases = await scrape_year(page, year, base_url)
                all_releases.extend(year_releases)
                await page.wait_for_timeout(2000)
        
        finally:
            await browser.close()
    
    unique_releases = list({item['url']: item for item in all_releases}.values())
    
    print(f"\n{'='*80}")
    print(f"📊 COLLECTION SUMMARY")
    print(f"{'='*80}")
    print(f"Total sales releases: {len(unique_releases)}")
    
    year_counts = {}
    for item in unique_releases:
        year = item.get('year', 'unknown')
        year_counts[year] = year_counts.get(year, 0) + 1
    
    print(f"\n📊 BY YEAR:")
    for year in sorted([y for y in year_counts.keys() if y != 'unknown'], reverse=True):
        print(f"  {year}: {year_counts[year]}")
    
    pdfs_downloaded, texts_saved = await download_files(unique_releases)
    
    results = {
        'company': 'Tata Motors',
        'years_scraped': years,
        'total_releases': len(unique_releases),
        'pdfs_downloaded': pdfs_downloaded,
        'texts_saved': texts_saved,
        'total_files': pdfs_downloaded + texts_saved,
        'year_breakdown': year_counts,
        'timestamp': datetime.now().isoformat(),
        'releases': unique_releases
    }
    
    results_file = OUTPUT_DIR / 'tata_working_results.json'
    results_file.write_text(json.dumps(results, indent=2))
    
    print(f"\n{'='*80}")
    print(f"🎉 COMPLETE")
    print(f"{'='*80}")
    print(f"Total Releases: {len(unique_releases)}")
    print(f"PDFs: {pdfs_downloaded}")
    print(f"Texts: {texts_saved}")
    print(f"Total Files: {pdfs_downloaded + texts_saved}")
    print(f"Results: {results_file}")

if __name__ == "__main__":
    asyncio.run(main())
