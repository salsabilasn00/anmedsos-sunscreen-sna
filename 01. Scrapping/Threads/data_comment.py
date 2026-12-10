import json
import re
import time
import random
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from playwright.sync_api import sync_playwright

from split_data import split_raw_data

CONFIG_FILE = Path("config.json")
AUTH_STATE_FILE = "threads_auth.json"
DATA_DIR = Path("data")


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
        "content": text.replace("\n", " ").strip(),
        "likes": like_count,
        "comments": comment_count,
        "reposts": repost_count,
        "views": 0,
        "url": f"https://www.threads.com/@{clean_user}/post/{code}" if clean_user and code else ""
    }


def extract_all_posts_from_json(obj, bucket: list):
    """Mengekstrak semua objek post/comment dari JSON di halaman detail."""
    if isinstance(obj, dict):
        if "thread_items" in obj and isinstance(obj["thread_items"], list):
            chain = []
            for ti in obj["thread_items"]:
                if isinstance(ti, dict) and "post" in ti:
                    p = parse_post_object(ti["post"])
                    if p and p["content"]:
                        chain.append(p)
            if chain:
                bucket.append(chain)
        elif "caption" in obj and ("taken_at" in obj or "pk" in obj):
            p = parse_post_object(obj)
            if p and p["content"]:
                bucket.append([p])
        for v in obj.values():
            extract_all_posts_from_json(v, bucket)
    elif isinstance(obj, list):
        for item in obj:
            extract_all_posts_from_json(item, bucket)


def extract_comments_from_dom(page, main_username: str, main_content: str):
    """Fallback membaca komentar langsung dari elemen HTML yang tampil di layar."""
    dom_comments = []
    time_els = page.locator("time[datetime]").all()
    for t_el in time_els:
        try:
            dt_iso = t_el.get_attribute("datetime") or ""
            if not dt_iso:
                continue
            dt_obj = datetime.fromisoformat(dt_iso.replace("Z", "+00:00"))
            dt_str = dt_obj.strftime("%Y-%m-%d %H:%M:%S")

            container = t_el.locator("xpath=ancestor::div[@data-pressable-container='true'][1]")
            if container.count() == 0:
                container = t_el.locator("xpath=../../../../..")

            raw_txt = container.inner_text()
            lines = [l.strip() for l in raw_txt.split("\n") if l.strip()]
            if len(lines) < 2:
                continue

            uname = lines[0].lstrip("@")
            # Buang baris username, indikator waktu pendek, dan angka metrik di akhir
            body_lines = []
            for l in lines[1:]:
                if re.match(r"^(\d+[smhdw]|\d+\s*(jam|mnt|dtk|hari|minggu)|\d+[KkMm]?)$", l, re.IGNORECASE):
                    continue
                if l in ("Balas", "Reply", "Suka", "Like", "Repost", "Bagikan", "Terjemahkan"):
                    continue
                body_lines.append(l)

            content = " ".join(body_lines).strip()
            if not content or content[:50] == main_content[:50]:
                continue

            dom_comments.append({
                "pk": f"{uname}_{dt_str}",
                "username": f"@{uname}",
                "datetime": dt_str,
                "content": content,
                "likes": 0,
                "comments": 0,
                "reposts": 0,
                "views": 0
            })
        except Exception:
            continue
    return dom_comments


def fetch_comments_for_post(page, post_url: str, main_user: str, main_content: str):
    raw_chains = []

    def on_resp(response):
        try:
            if "graphql" in response.url or "api/v1" in response.url:
                extract_all_posts_from_json(json.loads(response.text()), raw_chains)
        except Exception:
            pass

    page.on("response", on_resp)
    try:
        page.goto(post_url, timeout=45000, wait_until="domcontentloaded")
        time.sleep(3.5)

        # Baca semua tag <script type="application/json"> menggunakan all_text_contents()
        for s in page.locator('script[type="application/json"]').all_text_contents():
            try:
                extract_all_posts_from_json(json.loads(s), raw_chains)
            except Exception:
                pass

        # Scroll halaman tengah menggunakan JavaScript window.scrollBy
        for _ in range(4):
            page.evaluate("window.scrollBy(0, 1800)")
            time.sleep(1.8)

        dom_items = extract_comments_from_dom(page, main_user, main_content)
        for d_it in dom_items:
            raw_chains.append([d_it])

    except Exception as e:
        print(f"  [WARN] Gagal buka {post_url}: {e}")
    finally:
        page.remove_listener("response", on_resp)

    # Susun menjadi daftar komentar & sub-reply (buang post utamanya sendiri)
    structured = {}
    for chain in raw_chains:
        filtered = [p for p in chain if p["content"][:50] != main_content[:50]]
        if not filtered:
            continue
        comm = filtered[0]
        c_key = f"{comm['username']}_{comm['content'][:40]}"
        replies = filtered[1:] if len(filtered) > 1 else []
        if c_key not in structured or len(replies) > len(structured[c_key]["replies"]):
            structured[c_key] = {"data": comm, "replies": replies}

    return list(structured.values())


def find_post_urls_map(context, keyword: str, target_contents: set) -> dict:
    """Mencari URL untuk post yang ada di CSV atau ambil dari data_post.csv."""
    url_map = {}
    if Path("data_post.csv").exists():
        df_dp = pd.read_csv("data_post.csv", keep_default_na=False)
        for _, r in df_dp.iterrows():
            c_txt = str(r["content post"]).strip()
            if c_txt in target_contents and str(r["post_url"]).strip():
                url_map[c_txt] = str(r["post_url"]).strip()
    return url_map


def run_fill_comments():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    keywords = cfg.get("keywords", [])

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=False,
            channel="chrome",
            args=["--disable-blink-features=AutomationControlled", "--lang=id-ID"]
        )
        context = browser.new_context(
            storage_state=AUTH_STATE_FILE,
            viewport={"width": 1280, "height": 800},
            locale="id-ID",
            timezone_id="Asia/Jakarta"
        )
        page = context.new_page()

        for kw in keywords:
            slug = re.sub(r"[^a-z0-9]+", "_", kw.lower()).strip("_")
            raw_kw_path = DATA_DIR / f"sunscreen_reviews_raw_{slug}.csv"
            if not raw_kw_path.exists():
                continue

            df_raw = pd.read_csv(raw_kw_path, keep_default_na=False)
            df_unique_posts = df_raw.drop_duplicates(subset=["username_post", "content_post"]).copy()

            # Hanya buka post yang comments_post > 0
            posts_with_comm = df_unique_posts[
                pd.to_numeric(df_unique_posts["comments_post"], errors="coerce").fillna(0) > 0
            ]
            print(f"\n=======================================================")
            print(f"💬 Keyword '{kw}': {len(posts_with_comm)} dari {len(df_unique_posts)} post memiliki komentar.")
            print(f"=======================================================")

            url_map = find_post_urls_map(context, kw, set(posts_with_comm["content_post"]))

            # Jika keyword ke-2 belum ada post_url-nya di data_post.csv, cari cepat via search
            missing_urls = [
                r for _, r in posts_with_comm.iterrows()
                if r["content_post"] not in url_map
            ]
            if missing_urls:
                print(f"🔍 Mengambil link URL untuk {len(missing_urls)} post ber-komentar pada '{kw}'...")
                found_bucket = {}

                def on_s(resp):
                    try:
                        if "graphql" in resp.url or "api/v1" in resp.url:
                            obj = json.loads(resp.text())
                            chains_tmp = []
                            extract_all_posts_from_json(obj, chains_tmp)
                            for ch in chains_tmp:
                                for item in ch:
                                    found_bucket[item["content"]] = item["url"]
                    except Exception:
                        pass

                page.on("response", on_s)
                page.goto(f"https://www.threads.com/search?q={kw}&serp_type=default", timeout=60000)
                time.sleep(4)
                for s in page.locator('script[type="application/json"]').all_text_contents():
                    try:
                        chains_tmp = []
                        extract_all_posts_from_json(json.loads(s), chains_tmp)
                        for ch in chains_tmp:
                            for item in ch:
                                found_bucket[item["content"]] = item["url"]
                    except Exception:
                        pass

                for _ in range(25):
                    page.evaluate("window.scrollBy(0, 3000)")
                    time.sleep(2.2)
                    url_map.update(found_bucket)
                    if all(r["content_post"] in url_map for r in missing_urls):
                        break
                page.remove_listener("response", on_s)

            # Bangun ulang baris raw dengan komentar lengkap
            new_raw_rows = []
            comm_idx = 0
            for _, post_row in df_unique_posts.iterrows():
                c_count = int(pd.to_numeric(post_row["comments_post"], errors="coerce") or 0)
                c_txt = post_row["content_post"]
                p_url = url_map.get(c_txt, "")

                if c_count > 0 and p_url:
                    comm_idx += 1
                    print(f"  [{comm_idx}/{len(posts_with_comm)}] Membuka {post_row['username_post']} ({c_count} komen)...")
                    tree = fetch_comments_for_post(page, p_url, post_row["username_post"], c_txt)
                    print(f"     -> Berhasil ekstrak {len(tree)} komentar!")
                else:
                    tree = []

                if not tree:
                    new_raw_rows.append(post_row.to_dict())
                else:
                    for item in tree:
                        c_data = item["data"]
                        replies = item["replies"]
                        if not replies:
                            r_copy = post_row.to_dict()
                            r_copy.update({
                                "username_comment": c_data["username"],
                                "datetime_comment": c_data["datetime"],
                                "content_comment": c_data["content"],
                                "likes_comment": c_data["likes"],
                                "replies_comment": c_data["comments"],
                                "reposts_comment": c_data["reposts"],
                                "views_comment": 0,
                                "username_reply": "",
                                "datetime_reply": "",
                                "content_reply": ""
                            })
                            new_raw_rows.append(r_copy)
                        else:
                            for rep in replies:
                                r_copy = post_row.to_dict()
                                r_copy.update({
                                    "username_comment": c_data["username"],
                                    "datetime_comment": c_data["datetime"],
                                    "content_comment": c_data["content"],
                                    "likes_comment": c_data["likes"],
                                    "replies_comment": c_data["comments"],
                                    "reposts_comment": c_data["reposts"],
                                    "views_comment": 0,
                                    "username_reply": rep["username"],
                                    "datetime_reply": rep["datetime"],
                                    "content_reply": rep["content"]
                                })
                                new_raw_rows.append(r_copy)

            # Simpan kembali ke sunscreen_reviews_raw_<slug>.csv & jalankan split_data
            pd.DataFrame(new_raw_rows).to_csv(raw_kw_path, index=False, encoding="utf-8-sig")
            split_raw_data(input_csv=str(raw_kw_path), output_dir=str(DATA_DIR))

        browser.close()

    print("\nSELESAI! Sekarang tinggal jalankan 'preprocess.py' untuk membuat file _clean.csv!")


if __name__ == "__main__":
    run_fill_comments()