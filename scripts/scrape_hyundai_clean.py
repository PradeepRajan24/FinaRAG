#!/usr/bin/env python3
"""
HYUNDAI SALES DATA SCRAPER - CLEAN VERSION
Two-pass approach: 1) Collect all links, 2) Download files
"""

import asyncio
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from pathlib import Path
import json
import re
import requests
from datetime import datetime

OUTPUT_DIR = Path('data/hyundai_sales')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def sanitize_filename(filename):
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    if len(filename) > 200:
        filename = filename[:200]
    return filename

def download_pdf(url, output_path):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(response.content)
        return True
    except:
        return False

async def main():
    print("="*80)
    print("🚀 HYUNDAI SALES DATA SCRAPER - CLEAN VERSION")
    print("="*80)
    
    base_url = 'https://www.hyundai.com/in/en/hyundai-story/media-center/india-news'
    
    # PASS 1: Collect all sales press release links
    print(f"\n{'='*80}")
    print(f"PASS 1: COLLECTING LINKS")
    print(f"{'='*80}")
    
    all_items = []
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={'width': 1920, 'height': 1080})
        
        try:
            print(f"🌐 Loading: {base_url}")
            await page.goto(base_url, wait_until='networkidle', timeout=60000)
            await page.wait_for_timeout(5000)
            
            page_num = 1
            max_pages = 85
            
            while page_num <= max_pages:
                print(f"\n📄 Page {page_num}/{max_pages}")
                
                # Scroll
                for _ in range(5):
                    await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
                    await page.wait_for_timeout(300)
                
                # Extract HTML and parse with BeautifulSoup
                content = await page.content()
                soup = BeautifulSoup(content, 'html.parser')
                
                # Find all titles
                titles = soup.find_all('strong', class_='conTit')
                
                page_sales_count = 0
                for title_tag in titles:
                    text = title_tag.get_text(strip=True)
                    
                    if len(text) < 10:
                        continue
                    
                    # Filter: "sales" but NOT "institutional"
                    text_lower = text.lower()
                    if 'sales' in text_lower and 'institutional' not in text_lower:
                        # Find parent link
                        parent_link = title_tag.find_parent('a')
                        if parent_link:
                            onclick = parent_link.get('onclick', '')
                            
                            # Extract item number from onclick="goItem(X)"
                            match = re.search(r'goItem\((\d+)\)', onclick)
                            if match:
                                item_num = match.group(1)
                                all_items.append({
                                    'title': text,
                                    'item_num': item_num,
                                    'page_num': page_num
                                })
                                page_sales_count += 1
                                print(f"    ✓ {text[:60]}... (item {item_num})")
                
                print(f"  Found {page_sales_count} sales releases (Total: {len(all_items)})")
                
                # Pagination - use JavaScript goPage() function directly
                next_clicked = False
                next_page_num = page_num + 1
                
                # Scroll to pagination
                await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
                await page.wait_for_timeout(1000)
                
                # Try calling goPage() JavaScript function directly (most reliable)
                try:
                    # Check if goPage function exists and call it
                    result = await page.evaluate(f'''
                        () => {{
                            if (typeof goPage === 'function') {{
                                goPage({next_page_num});
                                return true;
                            }}
                            return false;
                        }}
                    ''')
                    
                    if result:
                        await page.wait_for_timeout(3000)
                        next_clicked = True
                        print(f"  → Called goPage({next_page_num}) via JavaScript")
                except Exception as e:
                    print(f"  DEBUG: goPage() failed: {str(e)[:50]}")
                
                # Fallback: Try clicking Next button
                if not next_clicked:
                    try:
                        next_btns = await page.query_selector_all('button.btnNext')
                        for next_btn in next_btns:
                            is_visible = await next_btn.is_visible()
                            is_disabled = await next_btn.evaluate('el => el.classList.contains("disabled") || el.disabled')
                            
                            if is_visible and not is_disabled:
                                await next_btn.scroll_into_view_if_needed()
                                await page.wait_for_timeout(300)
                                await next_btn.click(timeout=5000)
                                await page.wait_for_timeout(3000)
                                next_clicked = True
                                print(f"  → Clicked Next button")
                                break
                    except Exception as e:
                        print(f"  DEBUG: Next button click failed: {str(e)[:50]}")
                
                if not next_clicked:
                    print(f"  ✓ Reached last page at page {page_num}")
                    break
                
                page_num += 1
        
        finally:
            await browser.close()
    
    print(f"\n{'='*80}")
    print(f"📊 COLLECTION SUMMARY: Found {len(all_items)} sales releases")
    print(f"{'='*80}")
    
    # PASS 2: Download files
    print(f"\n{'='*80}")
    print(f"PASS 2: DOWNLOADING FILES")
    print(f"{'='*80}")
    
    pdfs_downloaded = 0
    texts_saved = 0
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        
        try:
            # Load base page first
            await page.goto(base_url, wait_until='domcontentloaded', timeout=60000)
            await page.wait_for_timeout(3000)
            
            for i, item in enumerate(all_items, 1):
                title = item['title']
                item_num = item['item_num']
                
                print(f"\n[{i}/{len(all_items)}] {title[:70]}...")
                
                filename = f"{i:03d}_{sanitize_filename(title)}.pdf"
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
                    # Call goItem() to navigate
                    await page.evaluate(f'goItem({item_num})')
                    await page.wait_for_timeout(3000)
                    
                    # Look for PDF
                    pdf_found = False
                    pdf_links = await page.query_selector_all('a[href*=".pdf"]')
                    for pdf_link in pdf_links:
                        try:
                            pdf_href = await pdf_link.get_attribute('href')
                            if pdf_href:
                                if pdf_href.startswith('/'):
                                    pdf_href = 'https://www.hyundai.com' + pdf_href
                                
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
                            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_=re.compile(r'content'))
                            
                            if main_content:
                                text_content = main_content.get_text(strip=True, separator='\n')
                                if len(text_content) > 100:
                                    txt_path.write_text(text_content, encoding='utf-8')
                                    print(f"  📝 Saved as text")
                                    texts_saved += 1
                        except:
                            pass
                    
                    # Go back to base page for next item
                    await page.goto(base_url, wait_until='domcontentloaded', timeout=20000)
                    await page.wait_for_timeout(1000)
                    
                except Exception as e:
                    print(f"  ❌ Error: {str(e)[:60]}")
                    # Try to recover by going back to base page
                    try:
                        await page.goto(base_url, wait_until='domcontentloaded', timeout=20000)
                        await page.wait_for_timeout(1000)
                    except:
                        pass
        
        finally:
            await browser.close()
    
    # Save results
    results = {
        'company': 'Hyundai Motor India',
        'total_releases': len(all_items),
        'pdfs_downloaded': pdfs_downloaded,
        'texts_saved': texts_saved,
        'total_files': pdfs_downloaded + texts_saved,
        'timestamp': datetime.now().isoformat(),
        'items': all_items
    }
    
    results_file = OUTPUT_DIR / 'hyundai_results.json'
    results_file.write_text(json.dumps(results, indent=2))
    
    print(f"\n{'='*80}")
    print(f"🎉 COMPLETE")
    print(f"{'='*80}")
    print(f"Total Releases: {len(all_items)}")
    print(f"PDFs: {pdfs_downloaded}")
    print(f"Texts: {texts_saved}")
    print(f"Total Files: {pdfs_downloaded + texts_saved}")

if __name__ == "__main__":
    asyncio.run(main())
