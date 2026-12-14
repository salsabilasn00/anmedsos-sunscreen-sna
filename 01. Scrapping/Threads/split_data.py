import re
import json
import hashlib
from pathlib import Path
import pandas as pd

CONFIG_FILE = Path("config.json")

RAW_COLUMNS = [
    "username_post", "datetime_post", "content_post", "likes_post",
    "comments_post", "reposts_post", "views_post",
    "username_comment", "datetime_comment", "content_comment",
    "likes_comment", "replies_comment", "reposts_comment", "views_comment",
    "username_reply", "datetime_reply", "content_reply"
]


def generate_hash(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def get_output_filenames(input_filename: str) -> tuple[str, str]:
    stem = Path(input_filename).stem
    prefix = "sunscreen_reviews_raw"
    if stem.startswith(prefix):
        suffix = stem[len(prefix):].lstrip("_")
    else:
        suffix = stem

    if suffix:
        return f"post_{suffix}.csv", f"comment_{suffix}.csv"
    return "post_raw.csv", "comment_raw.csv"


def load_raw_dataset(input_path: Path) -> pd.DataFrame:
    sample = pd.read_csv(input_path, nrows=1, header=None, encoding="utf-8-sig")
    first_col_val = str(sample.iloc[0, 0])
    if first_col_val.lower() == "username_post":
        return pd.read_csv(input_path, encoding="utf-8-sig", on_bad_lines="skip")
    return pd.read_csv(input_path, header=None, names=RAW_COLUMNS, encoding="utf-8-sig", on_bad_lines="skip")


def split_raw_data(input_csv: str, output_dir: str = "data"):
    input_path = Path(input_csv)
    if not input_path.exists():
        print(f"[SKIP] File belum ditemukan: {input_path}")
        return

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    post_filename, comment_filename = get_output_filenames(input_path.name)
    post_output_path = out_dir / post_filename
    comment_output_path = out_dir / comment_filename

    print(f"\n=======================================================")
    print(f"[SPLITTER] Membaca input: {input_path.name}")
    df_raw = load_raw_dataset(input_path)
    print(f"[INFO] Total baris mentah: {len(df_raw)}")
    print(f"[TARGET NAMA FILE] -> {post_filename} & {comment_filename}")
    print(f"=======================================================")

    post_key_cols = ["username_post", "datetime_post", "content_post"]
    post_metrics_cols = ["likes_post", "comments_post", "reposts_post", "views_post"]

    df_posts = df_raw[post_key_cols + post_metrics_cols].drop_duplicates(subset=post_key_cols).copy()
    df_posts.reset_index(drop=True, inplace=True)

    post_id_list = []
    post_id_map = {}

    for _, row in df_posts.iterrows():
        hash_seed = f"post|{row['username_post']}|{row['datetime_post']}|{row['content_post']}"
        p_id = generate_hash(hash_seed, length=16)
        post_id_list.append(p_id)
        key = (row["username_post"], row["datetime_post"], str(row["content_post"]))
        post_id_map[key] = p_id

    df_posts["post_id"] = post_id_list

    df_posts_clean = df_posts[[
        "post_id", "username_post", "datetime_post", "content_post",
        "likes_post", "comments_post", "reposts_post", "views_post"
    ]].rename(columns={
        "username_post": "username",
        "datetime_post": "datetime",
        "content_post": "content",
        "likes_post": "likes",
        "comments_post": "comments_count",
        "reposts_post": "reposts",
        "views_post": "views"
    })

    comments_extracted = []

    valid_comments = df_raw.dropna(subset=["content_comment"]).copy()
    valid_comments = valid_comments[valid_comments["content_comment"].astype(str).str.strip() != ""]
    comment_dedup_cols = ["username_post", "datetime_post", "content_post", "username_comment", "datetime_comment", "content_comment"]
    unique_comments = valid_comments.drop_duplicates(subset=comment_dedup_cols)

    for _, row in unique_comments.iterrows():
        p_key = (row["username_post"], row["datetime_post"], str(row["content_post"]))
        p_id = post_id_map.get(p_key, "UNKNOWN")
        c_hash_seed = f"comment|{p_id}|{row['username_comment']}|{row['datetime_comment']}|{row['content_comment']}"
        c_id = generate_hash(c_hash_seed, length=16)

        comments_extracted.append({
            "comment_id": c_id,
            "post_id": p_id,
            "type": "comment",
            "username": row["username_comment"],
            "datetime": row["datetime_comment"],
            "content": row["content_comment"],
            "likes": row.get("likes_comment", 0),
            "replies_count": row.get("replies_comment", 0),
            "reposts": row.get("reposts_comment", 0),
            "views": row.get("views_comment", 0)
        })

    valid_replies = df_raw.dropna(subset=["content_reply"]).copy()
    valid_replies = valid_replies[valid_replies["content_reply"].astype(str).str.strip() != ""]
    reply_dedup_cols = ["username_post", "datetime_post", "content_post", "username_reply", "datetime_reply", "content_reply"]
    unique_replies = valid_replies.drop_duplicates(subset=reply_dedup_cols)

    for _, row in unique_replies.iterrows():
        p_key = (row["username_post"], row["datetime_post"], str(row["content_post"]))
        p_id = post_id_map.get(p_key, "UNKNOWN")
        r_hash_seed = f"reply|{p_id}|{row['username_reply']}|{row['datetime_reply']}|{row['content_reply']}"
        r_id = generate_hash(r_hash_seed, length=16)

        comments_extracted.append({
            "comment_id": r_id,
            "post_id": p_id,
            "type": "reply",
            "username": row["username_reply"],
            "datetime": row["datetime_reply"],
            "content": row["content_reply"],
            "likes": 0,
            "replies_count": 0,
            "reposts": 0,
            "views": 0
        })

    cols_order = ["comment_id", "post_id", "type", "username", "datetime", "content", "likes", "replies_count", "reposts", "views"]
    df_comments_clean = pd.DataFrame(comments_extracted, columns=cols_order) if comments_extracted else pd.DataFrame(columns=cols_order)

    df_posts_clean.to_csv(post_output_path, index=False, encoding="utf-8-sig")
    df_comments_clean.to_csv(comment_output_path, index=False, encoding="utf-8-sig")

    print(f"1. Post File    : {post_output_path.name} ({len(df_posts_clean)} post unik)")
    print(f"2. Comment File : {comment_output_path.name} ({len(df_comments_clean)} baris comment/reply)")


if __name__ == "__main__":
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = cfg.get("output_dir", "data")
    for kw in cfg.get("keywords", []):
        slug = re.sub(r"[^a-z0-9]+", "_", kw.lower()).strip("_")
        split_raw_data(input_csv=f"{out_dir}/sunscreen_reviews_raw_{slug}.csv", output_dir=out_dir)
