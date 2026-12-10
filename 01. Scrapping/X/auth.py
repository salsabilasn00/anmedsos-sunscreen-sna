import os
import time
from pathlib import Path
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright, BrowserContext, Page

# Load environment variables
load_dotenv()

AUTH_STATE_FILE = Path("auth_state.json")

def check_logged_in(page: Page) -> bool:
    """Memeriksa apakah browser sudah dalam keadaan login di X."""
    try:
        page.goto("https://x.com/home", timeout=30000, wait_until="domcontentloaded")
        time.sleep(3)
        # Jika ada navigation bar atau input tweet, berarti sudah login
        if page.locator('[data-testid="AppTabBar_Home_Link"]').count() > 0 or \
           page.locator('[data-testid="tweetTextarea_0"]').count() > 0 or \
           "home" in page.url:
            return True
    except Exception:
        pass
    return False

def login_to_x(headless: bool = False) -> bool:
    """
    Melakukan login otomatis ke X menggunakan Playwright dan menyimpan sesi ke auth_state.json.
    Jika ada tantangan verifikasi (email/telepon/CAPTCHA), mode interaktif memungkinkan user menyelesaikan.
    """
    username = os.getenv("TWITTER_USERNAME")
    password = os.getenv("TWITTER_PASSWORD")
    email_or_phone = os.getenv("TWITTER_EMAIL_OR_PHONE")

    if not username or not password:
        raise ValueError(
            "TWITTER_USERNAME dan TWITTER_PASSWORD belum diisi di file .env! "
            "Silakan buka file .env dan masukkan username serta password akun X Anda."
        )

    print("[AUTH] Memulai proses login ke platform X...")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless, args=["--disable-blink-features=AutomationControlled"])
        
        # Buat context baru
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            viewport={"width": 1280, "height": 800}
        )
        page = context.new_page()

        try:
            page.goto("https://x.com/i/flow/login", timeout=60000, wait_until="domcontentloaded")
            time.sleep(3)

            # 1. Isi Username / Email
            print("[AUTH] Memasukkan username...")
            username_input = page.wait_for_selector('input[autocomplete="username"]', timeout=20000)
            username_input.fill(username)
            time.sleep(1)
            page.keyboard.press("Enter")
            time.sleep(3)

            # 2. Cek apakah ada verifikasi sekunder (telepon/email konfirmasi)
            secondary_input = page.locator('input[data-testid="ocfEnterTextTextInput"]')
            if secondary_input.count() > 0 and secondary_input.is_visible():
                print("[AUTH] Terdeteksi prompt verifikasi akun (email/nomor telepon)...")
                if email_or_phone:
                    secondary_input.fill(email_or_phone)
                    time.sleep(1)
                    page.keyboard.press("Enter")
                    time.sleep(3)
                else:
                    print("[AUTH] PERINGATAN: X meminta konfirmasi email/telepon tetapi TWITTER_EMAIL_OR_PHONE kosong di .env.")
                    print("[AUTH] Menunggu 30 detik agar Anda bisa mengisinya manual di browser...")
                    time.sleep(30)

            # 3. Isi Password
            print("[AUTH] Memasukkan password...")
            password_input = page.wait_for_selector('input[name="password"]', timeout=20000)
            password_input.fill(password)
            time.sleep(1)
            page.keyboard.press("Enter")
            time.sleep(5)

            # 4. Validasi keberhasilan login
            if check_logged_in(page):
                print("[AUTH] Login berhasil! Menyimpan sesi ke auth_state.json...")
                context.storage_state(path=str(AUTH_STATE_FILE))
                print(f"[AUTH] Sesi tersimpan di {AUTH_STATE_FILE}")
                return True
            else:
                print("[AUTH] Belum terdeteksi di halaman Home. Jika ada CAPTCHA / 2FA, silakan selesaikan manual di jendela browser...")
                # Berikan waktu jeda untuk manual handling jika ada 2FA
                for _ in range(12):
                    time.sleep(5)
                    if check_logged_in(page):
                        context.storage_state(path=str(AUTH_STATE_FILE))
                        print(f"[AUTH] Login berhasil setelah verifikasi manual! Sesi tersimpan di {AUTH_STATE_FILE}")
                        return True
                
                print("[AUTH] Gagal login secara otomatis. Periksa kembali kredensial di file .env.")
                return False

        except Exception as e:
            print(f"[AUTH ERROR] Terjadi kesalahan saat login: {e}")
            return False
        finally:
            browser.close()

def get_or_create_session(headless: bool = False) -> str:
    """Mengembalikan path file session jika valid, atau meminta login manual jika belum ada."""
    if AUTH_STATE_FILE.exists():
        print(f"[AUTH] Ditemukan file sesi {AUTH_STATE_FILE}. Menggunakan sesi yang tersimpan.")
        return str(AUTH_STATE_FILE)
    
    print("\n[AUTH NOTICE] File sesi 'auth_state.json' belum ditemukan.")
    print("Untuk menghindari pembatasan rate-limit/bot oleh X, silakan jalankan:")
    print("   python login_manual.py")
    print("Login sekali secara manual di browser yang terbuka, lalu jalankan kembali scraper.\n")
    raise RuntimeError("auth_state.json belum ada. Silakan jalankan 'python login_manual.py' terlebih dahulu.")

if __name__ == "__main__":
    login_to_x(headless=False)
