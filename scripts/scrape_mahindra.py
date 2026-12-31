#!/usr/bin/env python3
"""
MAHINDRA SALES DATA PDF SCRAPER - 10 YEARS
Downloads PDFs of sales/production data from Mahindra press releases
"""

import asyncio
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from pathlib import Path
import json
import re
import requests
from datetime import datetime

OUTPUT_DIR = Path('data/mahindra_sales')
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

def is_sales_release(text, url):
    """Check if this is a Mahindra AUTO sales press release - simple filter."""
    if not text or len(text) < 10:
        return False
    
    text_lower = text.lower()
    
    # Simple filter: must have "auto" AND "sells"
    has_auto = 'auto' in text_lower
    has_sells = 'sells' in text_lower
    
    return has_auto and has_sells

async def scrape_all_pages(page, section_name, base_url, max_pages):
    """Scrape all pages from a section (Latest or Archives) until 2015."""
    
    print(f"\n{'='*80}")
    print(f"📅 SCRAPING SECTION: {section_name}")
    print(f"{'='*80}")
    
    await page.goto(base_url, wait_until='domcontentloaded', timeout=60000)
    await page.wait_for_timeout(3000)
    
    all_sales_releases = []
    page_num = 1
    reached_2014 = False
    
    while page_num <= max_pages and not reached_2014:
        print(f"\n📄 Page {page_num}/{max_pages}")
        
        # Extract press releases from current page
        content = await page.content()
        soup = BeautifulSoup(content, 'html.parser')
        links = soup.find_all('a', href=True)
        
        # We'll check individual press releases instead of the whole page
        
        page_sales = []
        for link in links:
            text = link.get_text(strip=True)
            href = link.get('href', '')
            
            if not text or not href:
                continue
            
            if href.startswith('/'):
                href = 'https://www.mahindra.com' + href
            elif not href.startswith('http'):
                continue
            
            if is_sales_release(text, href):
                page_sales.append({
                    'title': text,
                    'url': href,
                    'section': section_name
                })
        
        # Remove duplicates on this page
        unique_page_sales = list({item['url']: item for item in page_sales}.values())
        all_sales_releases.extend(unique_page_sales)
        
        print(f"  Found {len(unique_page_sales)} automotive sales releases (Total: {len(all_sales_releases)})")
        
        # Show first few
        for i, release in enumerate(unique_page_sales[:3]):
            print(f"    {i+1}. {release['title'][:60]}...")
        

        
        # Try to click "Next" pagination
        try:
            next_clicked = False
            next_selectors = [
                'a:has-text("›")',
                'a:has-text("Next")',
                'a[title*="next"]',
                'a[rel="next"]',
                '.pager__item--next a',
                'li.pager__item--next a'
            ]
            
            for selector in next_selectors:
                try:
                    next_buttons = await page.query_selector_all(selector)
                    for next_btn in next_buttons:
                        if await next_btn.is_visible():
                            await next_btn.click()
                            await page.wait_for_timeout(2000)
                            next_clicked = True
                            break
                    if next_clicked:
                        break
                except:
                    continue
            
            if not next_clicked:
                print(f"  ✓ Reached last page at page {page_num}")
                break
            
            page_num += 1
            
        except Exception as e:
            print(f"  ✓ No more pages")
            break
    
    print(f"\n📈 Total automotive sales releases from {section_name}: {len(all_sales_releases)}")
    
    return all_sales_releases

async def download_files(releases):
    """Download PDFs or save text from press releases."""
    
    print(f"\n{'='*80}")
    print(f"📥 DOWNLOADING FILES FROM {len(releases)} PRESS RELEASES")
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
                # Extract better title from URL
                url_parts = release['url'].split('/')
                title = url_parts[-1] if url_parts else 'release'
                title = title.replace('-', ' ').title()
                
                print(f"\n[{i}/{len(releases)}] {title[:70]}...")
                
                year = release.get('year', 'unknown')
                filename = f"{year}_{i:03d}_{sanitize_filename(title)}.pdf"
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
                    response = await page.goto(release['url'], wait_until='domcontentloaded', timeout=20000)
                    
                    if response.status != 200:
                        print(f"  ❌ Status {response.status}")
                        continue
                    
                    await page.wait_for_timeout(2000)
                    
                    pdf_found = False
                    
                    # Look for PDF links
                    pdf_links = await page.query_selector_all('a[href*=".pdf"]')
                    for pdf_link in pdf_links:
                        try:
                            pdf_href = await pdf_link.get_attribute('href')
                            if pdf_href:
                                if pdf_href.startswith('/'):
                                    pdf_href = 'https://www.mahindra.com' + pdf_href
                                
                                if download_pdf(pdf_href, pdf_path):
                                    print(f"  ✅ Downloaded PDF")
                                    pdfs_downloaded += 1
                                    pdf_found = True
                                    break
                        except:
                            continue
                    
                    # Save as text if no PDF
                    if not pdf_found:
                        try:
                            content = await page.content()
                            soup = BeautifulSoup(content, 'html.parser')
                            
                            # Get actual title from page
                            h1_title = soup.find('h1')
                            if h1_title:
                                actual_title = h1_title.get_text(strip=True)
                                # Update filename with actual title
                                new_filename = f"{year}_{i:03d}_{sanitize_filename(actual_title)}.txt"
                                txt_path = OUTPUT_DIR / new_filename
                            
                            main_content = (
                                soup.find('main') or 
                                soup.find('article') or 
                                soup.find('div', class_=re.compile(r'content|press'))
                            )
                            
                            if main_content:
                                text_content = main_content.get_text(strip=True, separator='\n')
                                if len(text_content) > 100:
                                    txt_path.write_text(text_content, encoding='utf-8')
                                    print(f"  📝 Saved as text ({len(text_content)} chars)")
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
    """Main scraper - paginate through Latest and Archives."""
    
    print("="*80)
    print("🚀 MAHINDRA SALES DATA PDF SCRAPER")
    print("="*80)
    
    latest_url = 'https://www.mahindra.com/news-room/press-release'
    archive_url = 'https://www.mahindra.com/news-room/press-release/archive'
    
    all_releases = []
    
    # Step 1: Collect all press release URLs from Latest and Archives
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            viewport={'width': 1920, 'height': 1080}
        )
        page = await context.new_page()
        
        try:
            # Scrape Latest section (29 pages)
            print(f"🌐 Scraping Latest press releases...")
            latest_releases = await scrape_all_pages(page, 'Latest', latest_url, max_pages=30)
            all_releases.extend(latest_releases)
            
            await page.wait_for_timeout(3000)
            
            # Scrape Archives section (239 pages)
            print(f"\n🌐 Scraping Archives press releases...")
            archive_releases = await scrape_all_pages(page, 'Archives', archive_url, max_pages=250)
            all_releases.extend(archive_releases)
        
        finally:
            await browser.close()
    
    # Remove duplicates
    unique_releases = list({item['url']: item for item in all_releases}.values())
    
    print(f"\n{'='*80}")
    print(f"📊 COLLECTION SUMMARY")
    print(f"{'='*80}")
    print(f"Total press releases found: {len(all_releases)}")
    print(f"Unique press releases: {len(unique_releases)}")
    
    # Count by section
    section_counts = {}
    for item in unique_releases:
        section = item.get('section', 'unknown')
        section_counts[section] = section_counts.get(section, 0) + 1
    
    print(f"\n📊 BREAKDOWN BY SECTION:")
    for section, count in section_counts.items():
        print(f"  {section}: {count} press releases")
    
    # Step 2: Download files
    pdfs_downloaded, texts_saved = await download_files(unique_releases)
    
    # Step 3: Save results
    results = {
        'company': 'Mahindra & Mahindra',
        'sections_scraped': ['Latest', 'Archives'],
        'total_releases': len(unique_releases),
        'pdfs_downloaded': pdfs_downloaded,
        'texts_saved': texts_saved,
        'total_files': pdfs_downloaded + texts_saved,
        'section_breakdown': section_counts,
        'timestamp': datetime.now().isoformat(),
        'releases': unique_releases
    }
    
    results_file = OUTPUT_DIR / 'mahindra_results.json'
    results_file.write_text(json.dumps(results, indent=2))
    
    print(f"\n{'='*80}")
    print(f"🎉 MAHINDRA SCRAPING COMPLETE")
    print(f"{'='*80}")
    print(f"Total Press Releases: {len(unique_releases)}")
    print(f"PDFs Downloaded: {pdfs_downloaded}")
    print(f"Text Files Saved: {texts_saved}")
    print(f"Total Files: {pdfs_downloaded + texts_saved}")
    print(f"Results saved to: {results_file}")
    print(f"Output folder: {OUTPUT_DIR}")
    
    if pdfs_downloaded + texts_saved >= 80:
        print(f"\n🎉 SUCCESS: {pdfs_downloaded + texts_saved} files - EXCELLENT!")
    elif pdfs_downloaded + texts_saved >= 50:
        print(f"\n✅ GOOD: {pdfs_downloaded + texts_saved} files collected")
    else:
        print(f"\n⚠️  Got {pdfs_downloaded + texts_saved} files")

if __name__ == "__main__":
    asyncio.run(main())