import json
import os
import re
import time
import random
import urllib.parse
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
from playwright.sync_api import sync_playwright, Page, BrowserContext

from auth import get_or_create_session, AUTH_STATE_FILE

CONFIG_FILE = Path("config.json")

def load_config() -> Dict[str, Any]:
    """Membaca file konfigurasi dinamis."""
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def parse_metric(text: Optional[str]) -> int:
    """Mengonversi format metrik teks seperti '1.2K', '3M', dll ke integer."""
    if not text:
        return 0
    text = text.strip().replace(",", "")
    match = re.search(r"([\d\.]+)\s*([KkMmBb]?)", text)
    if not match:
        return 0
    val_str, unit = match.groups()
    try:
        val = float(val_str)
        if unit.upper() == "K":
            return int(val * 1_000)
        elif unit.upper() == "M":
            return int(val * 1_000_000)
        elif unit.upper() == "B":
            return int(val * 1_000_000_000)
        return int(val)
    except Exception:
        return 0

def extract_tweet_data_from_article(article) -> Dict[str, Any]:
    """Mengekstrak data standar, metrik, serta konteks 'Replying to' dari elemen article tweet."""
    data = {
        "username": "",
        "datetime": "",
        "content": "",
        "replying_to": [],
        "likes": 0,
        "comments": 0,
        "reposts": 0,
        "views": 0,
        "status_url": ""
    }
    try:
        # 1. Username / handle
        user_elem = article.locator('[data-testid="User-Name"]').first
        if user_elem.count() > 0:
            user_text = user_elem.inner_text()
            handles = re.findall(r"@[\w_]+", user_text)
            if handles:
                data["username"] = handles[0]
            else:
                data["username"] = user_text.split("\n")[0]

        # 2. Datetime
        time_elem = article.locator("time").first
        if time_elem.count() > 0:
            data["datetime"] = time_elem.get_attribute("datetime") or ""

        # 3. Konteks "Replying to" / "Membalas"
        # Digunakan untuk membedakan komentar langsung vs balasan ke komentar
        replying_elem = article.locator('xpath=.//div[contains(text(), "Replying to") or contains(text(), "Membalas")]').first
        if replying_elem.count() > 0:
            rep_text = replying_elem.inner_text()
            data["replying_to"] = re.findall(r"@[\w_]+", rep_text)
        else:
            # Cari dari anchor links yang ada di atas tweet text
            header_links = article.locator('a[href^="/"]').all()
            for hl in header_links:
                href = hl.get_attribute("href") or ""
                hl_text = hl.inner_text()
                if hl_text.startswith("@") and href.startswith("/"):
                    # Simpan kemungkinan reply target
                    pass

        # 4. Content text
        text_elem = article.locator('[data-testid="tweetText"]').first
        if text_elem.count() > 0:
            data["content"] = text_elem.inner_text().strip()

        # 5. URL
        links = article.locator('a[href*="/status/"]').all()
        for link in links:
            href = link.get_attribute("href")
            if href and "/status/" in href and not href.endswith("/photo/1") and not href.endswith("/analytics"):
                data["status_url"] = "https://x.com" + href.split("?")[0]
                break

        # 6. Metrics (Reply, Retweet, Like, Views)
        reply_elem = article.locator('[data-testid="reply"]').first
        if reply_elem.count() > 0:
            data["comments"] = parse_metric(reply_elem.inner_text())

        retweet_elem = article.locator('[data-testid="retweet"]').first
        if retweet_elem.count() > 0:
            data["reposts"] = parse_metric(retweet_elem.inner_text())

        like_elem = article.locator('[data-testid="like"]').first
        if like_elem.count() > 0:
            data["likes"] = parse_metric(like_elem.inner_text())

        analytics_elem = article.locator('a[href*="/analytics"]').first
        if analytics_elem.count() > 0:
            aria = analytics_elem.get_attribute("aria-label") or ""
            if aria:
                data["views"] = parse_metric(aria)
            if not data["views"]:
                data["views"] = parse_metric(analytics_elem.inner_text())

        if not data["views"]:
            group_elem = article.locator('div[role="group"]').first
            if group_elem.count() > 0:
                group_links = group_elem.locator('a').all()
                for gl in reversed(group_links):
                    gl_text = gl.inner_text()
                    gl_aria = gl.get_attribute("aria-label") or ""
                    if "view" in gl_aria.lower() or "tayangan" in gl_aria.lower():
                        data["views"] = parse_metric(gl_aria)
                        break
                    elif gl_text and re.search(r"[\d\.]+[KkMmBb]?", gl_text):
                        data["views"] = parse_metric(gl_text)
                        break

    except Exception as e:
        print(f"[WARN] Gagal mengekstrak sebagian elemen tweet: {e}")

    return data

def append_to_csv(rows: List[Dict[str, Any]], filepath: Path):
    """Menyimpan data langsung secara inkremental ke file CSV (Real-Time Append)."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    file_exists = filepath.exists()
    df.to_csv(filepath, mode="a", index=False, header=not file_exists, encoding="utf-8-sig")

def scrape_thread_conversations(
    page: Page,
    post_url: str,
    main_post_user: str
) -> List[Dict[str, Any]]:
    """
    Mengekstrak seluruh percakapan thread dan mengaitkan Reply (Level 3)
    ke Komentar yang tepat (Level 2) berdasarkan hierarki konteks balasan.
    """
    conversations = []
    if not post_url:
        return conversations

    try:
        page.goto(post_url, timeout=45000, wait_until="domcontentloaded")
        time.sleep(random.uniform(2.5, 4.0))

        processed_ids = set()
        stagnant_scrolls = 0
        max_stagnant_scrolls = 3

        comments_list = []  # Menyimpan daftar komentar level 2
        # Tiap item: { 'data': c_data, 'replies': [r_data, ...] }

        while stagnant_scrolls < max_stagnant_scrolls:
            # Periksa tombol ekspansi balasan
            expand_buttons = page.locator('button:has-text("Show replies"), button:has-text("Show more replies"), button:has-text("Balasan")').all()
            for btn in expand_buttons:
                try:
                    if btn.is_visible():
                        btn.click(timeout=1000)
                        time.sleep(1.0)
                except Exception:
                    pass

            articles = page.locator('article[data-testid="tweet"]').all()
            new_item_found = False

            # Artikel index 0 adalah tweet utama
            thread_articles = articles[1:] if len(articles) > 1 else []

            for art in thread_articles:
                t_data = extract_tweet_data_from_article(art)
                item_key = (t_data["username"], t_data["datetime"], t_data["content"][:40])

                if not t_data["content"] and not t_data["username"]:
                    continue

                if item_key in processed_ids:
                    continue

                processed_ids.add(item_key)
                new_item_found = True

                reply_targets = t_data.get("replying_to", [])

                # Logika Penentuan Level:
                # Kasus 1: Jika tweet ini membalas user dari komentar sebelumnya (bukan hanya membalas main OP),
                # atau jika di atasnya ada komentar yang menunggu balasan, masukkan sebagai Level 3 Reply!
                is_sub_reply = False
                if comments_list:
                    last_comment = comments_list[-1]
                    last_comment_user = last_comment["data"]["username"]

                    # Jika membalas username komentar sebelumnya:
                    if last_comment_user in reply_targets:
                        is_sub_reply = True
                    # Atau jika OP utama (@dehaagusti) membalas tepat setelah sebuah komentar dari audiens:
                    elif t_data["username"] == main_post_user and last_comment_user != main_post_user:
                        is_sub_reply = True

                if is_sub_reply and comments_list:
                    # Masukkan sebagai Level 3 (Reply ke komentar sebelumnya)
                    comments_list[-1]["replies"].append(t_data)
                else:
                    # Masukkan sebagai Level 2 (Komentar baru ke postingan utama)
                    comments_list.append({
                        "data": t_data,
                        "replies": []
                    })

            if new_item_found:
                stagnant_scrolls = 0
            else:
                stagnant_scrolls += 1

            page.mouse.wheel(0, 800)
            time.sleep(random.uniform(1.8, 2.5))

        return comments_list

    except Exception as e:
        print(f"[WARN] Kendala saat mengambil thread percakapan dari {post_url}: {e}")
        return []

def scrape_keyword(
    context: BrowserContext,
    keyword: str,
    start_date: str,
    end_date: str,
    output_csv: Path,
    lang: str = "",
    use_exact_match: bool = False,
    search_mode: str = "top"
) -> int:
    """Mengekstrak tweet dan menyusun hierarki Post -> Comment -> Reply dengan presisi."""
    page = context.new_page()
    total_rows_keyword = 0

    kw_str = f'"{keyword}"' if use_exact_match else keyword
    query = f"{kw_str} since:{start_date} until:{end_date}"
    if lang and lang.strip():
        query += f" lang:{lang.strip()}"

    encoded_query = urllib.parse.quote(query)
    
    # Mode Pencarian: 'top' (paling relevan & engagement tinggi) vs 'live' (terbaru kronologis)
    if search_mode.lower() in ["live", "latest"]:
        search_url = f"https://x.com/search?q={encoded_query}&f=live"
    else:
        # Default: Tab TOP (rekomendasi, review viral, diskusi otentik)
        search_url = f"https://x.com/search?q={encoded_query}"

    print(f"\n=======================================================")
    print(f"[SCRAPER] Memulai pencarian kata kunci : {keyword}")
    print(f"[MODE]    Tab {search_mode.upper()} (Paling Relevan)")
    print(f"[QUERY]   {query}")
    print(f"[URL]     {search_url}")
    print(f"=======================================================")

    try:
        page.goto(search_url, timeout=60000, wait_until="domcontentloaded")
        time.sleep(random.uniform(3.5, 5.0))

        processed_urls = set()
        stagnant_scrolls = 0
        max_stagnant_scrolls = 5

        while stagnant_scrolls < max_stagnant_scrolls:
            articles = page.locator('article[data-testid="tweet"]').all()
            new_post_found = False

            for art in articles:
                post_data = extract_tweet_data_from_article(art)
                url = post_data["status_url"]

                if not url or url in processed_urls:
                    continue

                processed_urls.add(url)
                new_post_found = True
                print(f"\n[POST #{len(processed_urls)}] @{post_data['username']} | Views: {post_data['views']} | Likes: {post_data['likes']}")
                print(f"Content: {post_data['content'][:70]}...")

                # Buka halaman tweet detail di tab terpisah untuk mengambil percakapan berjenjang
                detail_page = context.new_page()
                comments_tree = scrape_thread_conversations(
                    page=detail_page,
                    post_url=url,
                    main_post_user=post_data["username"]
                )
                detail_page.close()

                # Susun rows untuk post ini sesuai relasi Post -> Comment -> Reply
                current_post_rows = []

                if not comments_tree:
                    current_post_rows.append({
                        "username_post": post_data["username"],
                        "datetime_post": post_data["datetime"],
                        "content_post": post_data["content"],
                        "likes_post": post_data["likes"],
                        "comments_post": post_data["comments"],
                        "reposts_post": post_data["reposts"],
                        "views_post": post_data["views"],
                        "username_comment": "",
                        "datetime_comment": "",
                        "content_comment": "",
                        "likes_comment": "",
                        "replies_comment": "",
                        "reposts_comment": "",
                        "views_comment": "",
                        "username_reply": "",
                        "datetime_reply": "",
                        "content_reply": ""
                    })
                else:
                    for item in comments_tree:
                        c_data = item["data"]
                        sub_replies = item["replies"]

                        if not sub_replies:
                            current_post_rows.append({
                                "username_post": post_data["username"],
                                "datetime_post": post_data["datetime"],
                                "content_post": post_data["content"],
                                "likes_post": post_data["likes"],
                                "comments_post": post_data["comments"],
                                "reposts_post": post_data["reposts"],
                                "views_post": post_data["views"],
                                "username_comment": c_data["username"],
                                "datetime_comment": c_data["datetime"],
                                "content_comment": c_data["content"],
                                "likes_comment": c_data["likes"],
                                "replies_comment": c_data["comments"],
                                "reposts_comment": c_data["reposts"],
                                "views_comment": c_data["views"],
                                "username_reply": "",
                                "datetime_reply": "",
                                "content_reply": ""
                            })
                        else:
                            for r_data in sub_replies:
                                current_post_rows.append({
                                    "username_post": post_data["username"],
                                    "datetime_post": post_data["datetime"],
                                    "content_post": post_data["content"],
                                    "likes_post": post_data["likes"],
                                    "comments_post": post_data["comments"],
                                    "reposts_post": post_data["reposts"],
                                    "views_post": post_data["views"],
                                    "username_comment": c_data["username"],
                                    "datetime_comment": c_data["datetime"],
                                    "content_comment": c_data["content"],
                                    "likes_comment": c_data["likes"],
                                    "replies_comment": c_data["comments"],
                                    "reposts_comment": c_data["reposts"],
                                    "views_comment": c_data["views"],
                                    "username_reply": r_data["username"],
                                    "datetime_reply": r_data["datetime"],
                                    "content_reply": r_data["content"]
                                })

                # Simpan real-time ke file CSV
                append_to_csv(current_post_rows, output_csv)
                total_rows_keyword += len(current_post_rows)
                print(f"[AUTO-SAVED] Berhasil menyimpan {len(current_post_rows)} baris terstruktur ke {output_csv.name}")

            if new_post_found:
                stagnant_scrolls = 0
            else:
                stagnant_scrolls += 1

            page.mouse.wheel(0, 1200)
            time.sleep(random.uniform(2.5, 4.0))

        print(f"[SELESAI KEYWORD] Total post '{keyword}': {len(processed_urls)} | Baris tersimpan: {total_rows_keyword}")

    except Exception as e:
        print(f"[ERROR] Kendala saat pencarian keyword '{keyword}': {e}")
    finally:
        page.close()

    return total_rows_keyword

def run_scraper():
    """Fungsi utama menjalankan scraping dengan struktur hierarki akurat."""
    config = load_config()
    keywords = config.get("keywords", [])
    start_date = config.get("start_date", "2024-04-01")
    end_date = config.get("end_date", "2024-09-30")
    lang = config.get("language", "")
    use_exact_match = config.get("use_exact_match", False)
    search_mode = config.get("search_mode", "top")
    headless = config.get("headless", False)
    
    output_dir = Path(config.get("output_dir", "data"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / config.get("output_csv", "sunscreen_reviews_raw.csv")

    session_file = get_or_create_session(headless=headless)

    print(f"\n[INFO] Data akan LANGSUNG DITULIS secara real-time ke: {output_csv.resolve()}")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=headless,
            args=["--disable-blink-features=AutomationControlled"]
        )
        context = browser.new_context(
            storage_state=session_file,
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            viewport={"width": 1280, "height": 800}
        )

        try:
            for kw in keywords:
                scrape_keyword(
                    context=context,
                    keyword=kw,
                    start_date=start_date,
                    end_date=end_date,
                    output_csv=output_csv,
                    lang=lang,
                    use_exact_match=use_exact_match,
                    search_mode=search_mode
                )
                time.sleep(random.uniform(4.0, 7.0))

        finally:
            browser.close()

    if output_csv.exists():
        df_all = pd.read_csv(output_csv)
        initial_len = len(df_all)
        df_all.drop_duplicates(subset=["username_post", "content_post", "content_comment", "content_reply"], inplace=True)
        df_all.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"\n[SELESAI PENUH] Total baris akhir setelah dedup: {len(df_all)} (sebelumnya {initial_len})")

if __name__ == "__main__":
    run_scraper()
