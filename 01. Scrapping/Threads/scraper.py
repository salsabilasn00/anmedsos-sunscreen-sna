import json
import re
import time
import random
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any


import pandas as pd
from playwright.sync_api import sync_playwright, BrowserContext

CONFIG_FILE = Path("config.json")
AUTH_STATE_FILE = "threads_auth.json"
EXISTING_POST_CSV = Path("data_post.csv")

RAW_COLUMNS = [
    "username_post", "datetime_post", "content_post", "likes_post",
    "comments_post", "reposts_post", "views_post",
    "username_comment", "datetime_comment", "content_comment",
    "likes_comment", "replies_comment", "reposts_comment", "views_comment",
    "username_reply", "datetime_reply", "content_reply"
]

SUNSCREEN_REGEX = re.compile(
    r"\b(sunscreen|sunscreens|sunscreennya|sunblock|sunblok|spf|pa\+|tabir\s*surya|uv|reapply|ss|sc)\b",
    re.IGNORECASE
)

# 1. Blacklist kata khas Malaysia (Melayu) & mata uang Ringgit (RM)
MALAY_BLACKLIST_REGEX = re.compile(
    r"\b(korang|korg|awak|takde|takkan|kat\s+watsons|kat\s+guardian|kat\s+mana|macam\s+mana|"
    r"guna\s+sunscreen|berkesan|kesan\s+buruk|pelindung\s+suria|pencuci\s+muka|"
    r"rm\s?\d+|ringgit|myr|malaysia|klcc|selangor|johor|penang|sabah|sarawak|"
    r"best\s+gila|teruk|elok|senang\s+blend|tak\s+melekit|melekit|tak\s+berminyak|"
    r"tak\s+pedih|tak\s+whitecast|kulit\s+korg|muka\s+korg|sis\s+pakai)\b",
    re.IGNORECASE
)

# 2. Penanda wajib Bahasa Indonesia (agar post full Inggris/luar negeri & Melayu terfilter)
INDO_MARKER_REGEX = re.compile(
    r"\b(aku|gua|gue|gw|saya|kalian|banget|bgt|bgtt|buat|udah|udh|sudah|"
    r"gak|ga|ngga|nggak|enggak|tdk|tidak|bukan|kalo|kalau|klo|pakai|pake|make|"
    r"bikin|membuat|cocok|bagus|murah|mahal|beli|rekomendasi|rekomen|dong|sih|aja|doang|"
    r"tapi|tp|karena|krn|karna|yang|yg|sama|sm|dari|dr|untuk|utk|di\s+aku|di\s+kulitku|"
    r"kulit|wajah|muka|jerawat|berminyak|kering|kusam|perih|lengket|ringan|meresap|nyerep)\b",
    re.IGNORECASE
)


def is_valid_indonesian_sunscreen_post(text: str) -> bool:
    """Memastikan teks membahas sunscreen DAN menggunakan Bahasa Indonesia (bukan Malaysia/Inggris murni)."""
    if not isinstance(text, str) or not text.strip():
        return False
    if not SUNSCREEN_REGEX.search(text):
        return False
    if MALAY_BLACKLIST_REGEX.search(text):
        return False
    if not INDO_MARKER_REGEX.search(text):
        return False
    return True


def load_config() -> Dict[str, Any]:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def append_to_csv(rows: List[Dict[str, Any]], filepath: Path):
    if not rows:
        return
    df = pd.DataFrame(rows)[RAW_COLUMNS]
    file_exists = filepath.exists()
    df.to_csv(filepath, mode="a", index=False, header=not file_exists, encoding="utf-8-sig")


def parse_post_object(post_obj: dict):
    if not isinstance(post_obj, dict):
        return None
    caption_obj = post_obj.get("caption")
    text = caption_obj.get("text", "") if isinstance(caption_obj, dict) else ""
    taken_at = post_obj.get("taken_at")
    user_obj = post_obj.get("user", {})
    username = user_obj.get("username", "") if isinstance(user_obj, dict) else ""
    code = post_obj.get("code", "")
    pk = str(post_obj.get("pk") or post_obj.get("id") or "")

    if not taken_at or (not text and not username):
        return None

    like_count = post_obj.get("like_count", 0) or 0
    text_info = post_obj.get("text_post_app_info", {}) or {}
    comment_count = text_info.get("direct_reply_count", 0) or 0
    repost_count = (text_info.get("repost_count", 0) or 0) + (text_info.get("quote_count", 0) or 0)
    post_dt = datetime.fromtimestamp(int(taken_at), tz=timezone.utc)

    clean_user = username.lstrip("@")
    return {
        "pk": pk,
        "username": f"@{clean_user}" if clean_user else "",
        "datetime": post_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp_utc": post_dt,
        "content": text.replace("\n", " ").strip(),
        "likes": like_count,
        "comments": comment_count,
        "reposts": repost_count,
        "views": 0,
        "status_url": f"https://www.threads.com/@{clean_user}/post/{code}" if clean_user and code else ""
    }


def extract_search_posts(obj, bucket: dict):
    if isinstance(obj, dict):
        if "caption" in obj and ("taken_at" in obj or "pk" in obj):
            p = parse_post_object(obj)
            if p and p["content"]:
                bucket[p["pk"] or p["status_url"]] = p
        for v in obj.values():
            extract_search_posts(v, bucket)
    elif isinstance(obj, list):
        for item in obj:
            extract_search_posts(item, bucket)


def extract_comment_chains(obj, main_pk: str, chains: list):
    if isinstance(obj, dict):
        if "thread_items" in obj and isinstance(obj["thread_items"], list):
            items = []
            for ti in obj["thread_items"]:
                if isinstance(ti, dict) and "post" in ti:
                    p = parse_post_object(ti["post"])
                    if p:
                        items.append(p)
            items = [it for it in items if str(it["pk"]) != str(main_pk)]
            if len(items) == 1:
                chains.append({"data": items[0], "replies": []})
            elif len(items) >= 2:
                chains.append({"data": items[0], "replies": items[1:]})
        for v in obj.values():
            extract_comment_chains(v, main_pk, chains)
    elif isinstance(obj, list):
        for item in obj:
            extract_comment_chains(item, main_pk, chains)


def scrape_thread_conversations(context: BrowserContext, post_url: str, main_pk: str, comment_count: int):
    if not post_url or int(comment_count) == 0:
        return []

    detail_page = context.new_page()
    chains = []
    try:
        def on_resp(response):
            try:
                if "graphql" in response.url or "api/v1" in response.url:
                    extract_comment_chains(json.loads(response.text()), main_pk, chains)
            except Exception:
                pass

        detail_page.on("response", on_resp)
        detail_page.goto(post_url, timeout=45000, wait_until="domcontentloaded")
        time.sleep(random.uniform(2.5, 3.5))

        for s in detail_page.locator('script[type="application/json"]').all_inner_texts():
            try:
                extract_comment_chains(json.loads(s), main_pk, chains)
            except Exception:
                pass

        stagnant = 0
        last_len = 0
        while stagnant < 3:
            if len(chains) == last_len:
                stagnant += 1
            else:
                stagnant = 0
                last_len = len(chains)
            detail_page.mouse.wheel(0, 2500)
            time.sleep(random.uniform(1.5, 2.2))

        detail_page.remove_listener("response", on_resp)
    except Exception as e:
        print(f"[WARN] Kendala saat mengambil percakapan dari {post_url}: {e}")
    finally:
        detail_page.close()

    unique_tree = {}
    for item in chains:
        c_pk = item["data"]["pk"]
        # Filter juga komentar yang berbahasa Melayu/Malaysia jika ada
        if MALAY_BLACKLIST_REGEX.search(item["data"]["content"]):
            continue
        if c_pk not in unique_tree:
            unique_tree[c_pk] = item
    return list(unique_tree.values())


def build_rows_for_post(post_data: dict, comments_tree: list) -> List[Dict[str, Any]]:
    rows = []
    if not comments_tree:
        rows.append({
            "username_post": post_data["username"],
            "datetime_post": post_data["datetime"],
            "content_post": post_data["content"],
            "likes_post": post_data["likes"],
            "comments_post": post_data["comments"],
            "reposts_post": post_data["reposts"],
            "views_post": post_data.get("views", 0),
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
                rows.append({
                    "username_post": post_data["username"],
                    "datetime_post": post_data["datetime"],
                    "content_post": post_data["content"],
                    "likes_post": post_data["likes"],
                    "comments_post": post_data["comments"],
                    "reposts_post": post_data["reposts"],
                    "views_post": post_data.get("views", 0),
                    "username_comment": c_data["username"],
                    "datetime_comment": c_data["datetime"],
                    "content_comment": c_data["content"],
                    "likes_comment": c_data["likes"],
                    "replies_comment": c_data["comments"],
                    "reposts_comment": c_data["reposts"],
                    "views_comment": c_data.get("views", 0),
                    "username_reply": "",
                    "datetime_reply": "",
                    "content_reply": ""
                })
            else:
                for r_data in sub_replies:
                    rows.append({
                        "username_post": post_data["username"],
                        "datetime_post": post_data["datetime"],
                        "content_post": post_data["content"],
                        "likes_post": post_data["likes"],
                        "comments_post": post_data["comments"],
                        "reposts_post": post_data["reposts"],
                        "views_post": post_data.get("views", 0),
                        "username_comment": c_data["username"],
                        "datetime_comment": c_data["datetime"],
                        "content_comment": c_data["content"],
                        "likes_comment": c_data["likes"],
                        "replies_comment": c_data["comments"],
                        "reposts_comment": c_data["reposts"],
                        "views_comment": c_data.get("views", 0),
                        "username_reply": r_data["username"],
                        "datetime_reply": r_data["datetime"],
                        "content_reply": r_data["content"]
                    })
    return rows


def scrape_keyword(
    context: BrowserContext,
    keyword: str,
    start_dt: datetime,
    end_dt: datetime,
    max_posts: int,
    raw_main_csv: Path,
    raw_kw_csv: Path
):
    already_saved = set()
    if raw_kw_csv.exists():
        try:
            df_ex = pd.read_csv(raw_kw_csv, keep_default_na=False)
            already_saved = set(df_ex["content_post"].astype(str).str.strip())
            print(f"[RESUME] '{keyword}' sudah memiliki {len(already_saved)} post unik di {raw_kw_csv.name}")
        except Exception:
            pass

    post_counter = len(already_saved)
    if post_counter >= max_posts:
        print(f"[INFO] Keyword '{keyword}' sudah mencapai batas {max_posts} post.")
        return

    # Gunakan cache data_post.csv jika ada
    if EXISTING_POST_CSV.exists():
        df_existing = pd.read_csv(EXISTING_POST_CSV, keep_default_na=False)
        df_kw = df_existing[df_existing["keyword"].str.lower() == keyword.lower()]
        if len(df_kw) > 0:
            print(f"\n=======================================================")
            print(f"[CACHE] Memfilter post Indonesia '{keyword}' dari data_post.csv (Maks {max_posts} post)")
            print(f"=======================================================")
            for _, row in df_kw.iterrows():
                if post_counter >= max_posts:
                    print(f"[BATAS TERCAPAI] Mencapai {max_posts} post untuk '{keyword}'.")
                    break
                content_str = str(row["content post"]).strip()
                if not is_valid_indonesian_sunscreen_post(content_str) or content_str in already_saved:
                    continue

                post_counter += 1
                uname = str(row["username yg posting"]).strip().lstrip("@")
                post_data = {
                    "pk": str(row["post_pk"]),
                    "username": f"@{uname}" if uname else "",
                    "datetime": str(row["datetime post"]),
                    "content": content_str,
                    "likes": int(row["jumlah likes"] or 0),
                    "comments": int(row["jumlah comment"] or 0),
                    "reposts": int(row["jumlah repost"] or 0),
                    "views": 0,
                    "status_url": str(row["post_url"])
                }

                print(f"\n[POST ID #{post_counter}/{max_posts}] {post_data['username']} | Likes: {post_data['likes']} | Comments: {post_data['comments']}")
                print(f"Content: {post_data['content'][:75]}...")

                comments_tree = scrape_thread_conversations(
                    context=context,
                    post_url=post_data["status_url"],
                    main_pk=post_data["pk"],
                    comment_count=post_data["comments"]
                )
                rows_to_save = build_rows_for_post(post_data, comments_tree)
                append_to_csv(rows_to_save, raw_kw_csv)
                append_to_csv(rows_to_save, raw_main_csv)
                already_saved.add(content_str)
                print(f"[AUTO-SAVED] +{len(rows_to_save)} baris -> {raw_kw_csv.name}")
            return

    # Jika belum ada di data_post.csv, cari langsung di Threads
    page = context.new_page()
    discovered_posts = {}
    processed_pks = set()

    def on_search_resp(response):
        try:
            if "graphql" in response.url or "api/v1" in response.url:
                extract_search_posts(json.loads(response.text()), discovered_posts)
        except Exception:
            pass

    page.on("response", on_search_resp)
    search_url = f"https://www.threads.com/search?q={urllib.parse.quote(keyword)}&serp_type=default"
    print(f"\n=======================================================")
    print(f"[SCRAPER] Memulai pencarian kata kunci (Filter Indonesia): {keyword}")
    print(f"=======================================================")

    try:
        page.goto(search_url, timeout=60000, wait_until="domcontentloaded")
        time.sleep(4.0)

        for s in page.locator('script[type="application/json"]').all_inner_texts():
            try:
                extract_search_posts(json.loads(s), discovered_posts)
            except Exception:
                pass

        stagnant_scrolls = 0
        while stagnant_scrolls < 6 and post_counter < max_posts:
            new_post_found = False
            for pk, post_data in list(discovered_posts.items()):
                if post_counter >= max_posts:
                    break
                if pk in processed_pks:
                    continue
                processed_pks.add(pk)
                new_post_found = True

                if not (start_dt <= post_data["timestamp_utc"] <= end_dt):
                    continue
                if not is_valid_indonesian_sunscreen_post(post_data["content"]) or post_data["content"] in already_saved:
                    continue

                post_counter += 1
                print(f"\n[POST ID #{post_counter}/{max_posts}] {post_data['username']} | Likes: {post_data['likes']} | Comments: {post_data['comments']}")
                print(f"Content: {post_data['content'][:75]}...")

                comments_tree = scrape_thread_conversations(
                    context=context,
                    post_url=post_data["status_url"],
                    main_pk=pk,
                    comment_count=post_data["comments"]
                )
                rows_to_save = build_rows_for_post(post_data, comments_tree)
                append_to_csv(rows_to_save, raw_kw_csv)
                append_to_csv(rows_to_save, raw_main_csv)
                already_saved.add(post_data["content"])
                print(f"[AUTO-SAVED] +{len(rows_to_save)} baris -> {raw_kw_csv.name}")

            if post_counter >= max_posts:
                print(f"[BATAS TERCAPAI] Mencapai {max_posts} post untuk '{keyword}'.")
                break

            stagnant_scrolls = 0 if new_post_found else stagnant_scrolls + 1
            page.keyboard.press("End")
            page.mouse.wheel(0, 3500)
            time.sleep(random.uniform(2.5, 3.5))
    finally:
        page.close()


def run_scraper():
    config = load_config()
    keywords = config.get("keywords", ["sunscreen untuk dry skin", "sunscreen daily"])
    start_str = config.get("start_date", "2026-04-01")
    end_str = config.get("end_date", "2026-09-30")
    max_posts = int(config.get("max_posts", 500))
    headless = config.get("headless", False)

    start_dt = datetime.strptime(start_str, "%Y-%m-%d").replace(hour=0, minute=0, second=0, tzinfo=timezone.utc)
    end_dt = datetime.strptime(end_str, "%Y-%m-%d").replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)

    output_dir = Path(config.get("output_dir", "data"))
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_main_csv = output_dir / config.get("output_csv", "sunscreen_reviews_raw.csv")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=headless,
            channel="chrome",
            args=["--disable-blink-features=AutomationControlled", "--lang=id-ID"]
        )
        # Set Locale, Timezone, dan Geolocation ke Jakarta, Indonesia!
        context = browser.new_context(
            storage_state=AUTH_STATE_FILE,
            viewport={"width": 1280, "height": 800},
            locale="id-ID",
            timezone_id="Asia/Jakarta",
            geolocation={"latitude": -6.2088, "longitude": 106.8456},
            permissions=["geolocation"],
            extra_http_headers={"Accept-Language": "id-ID,id;q=0.9"}
        )

        try:
            for kw in keywords:
                slug = re.sub(r"[^a-z0-9]+", "_", kw.lower()).strip("_")
                raw_kw_csv = output_dir / f"sunscreen_reviews_raw_{slug}.csv"
                scrape_keyword(context, kw, start_dt, end_dt, max_posts, raw_main_csv, raw_kw_csv)
        except KeyboardInterrupt:
            print("\n[INFO] Scraping dihentikan manual. Data sejauh ini sudah aman di folder 'data/'.")
        finally:
            browser.close()

    print("\n[SELESAI SCRAPER] Sekarang kamu bisa lanjut jalankan 'split_data.py'!")


if __name__ == "__main__":
    run_scraper()
