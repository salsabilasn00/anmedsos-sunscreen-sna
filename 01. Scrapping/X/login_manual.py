import time
from pathlib import Path
from playwright.sync_api import sync_playwright

USER_DATA_DIR = Path("browser_profile")
AUTH_STATE_FILE = Path("auth_state.json")

def open_manual_login():
    """
    Membuka jendela browser Playwright agar pengguna dapat
    login secara manual (bebas dari deteksi bot form-filling X).
    Setelah login berhasil, session akan disimpan ke auth_state.json.
    """
    print("\n=======================================================")
    print("[LOGIN MANUAL] Membuka jendela browser...")
    print("Petunjuk:")
    print("1. Silakan login ke akun X Anda secara manual di jendela browser yang muncul.")
    print("2. Selesaikan verifikasi email / SMS / CAPTCHA jika diminta.")
    print("3. Setelah berhasil masuk ke halaman Beranda/Home (timeline utama muncul),")
    print("   kembali ke terminal ini dan tekan ENTER untuk menyimpan sesi.")
    print("=======================================================\n")

    USER_DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        launch_args = {
            "user_data_dir": str(USER_DATA_DIR),
            "headless": False,
            "args": [
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox"
            ],
            "viewport": {"width": 1280, "height": 800}
        }
        
        try:
            # Coba menggunakan Google Chrome lokal jika terinstall
            context = p.chromium.launch_persistent_context(channel="chrome", **launch_args)
        except Exception:
            # Fallback ke Chromium Playwright bawaan
            context = p.chromium.launch_persistent_context(**launch_args)

        page = context.pages[0] if context.pages else context.new_page()
        page.goto("https://x.com/login", wait_until="domcontentloaded")

        input("\n>>> Setelah Anda BERHASIL LOGIN dan melihat halaman Beranda X, tekan [ENTER] di terminal ini... <<<\n")

        # Simpan state ke auth_state.json
        context.storage_state(path=str(AUTH_STATE_FILE))
        print(f"\n[SUKSES] Sesi login berhasil disimpan ke {AUTH_STATE_FILE.resolve()}!")
        print("[INFO] Selanjutnya, Anda bisa langsung menjalankan 'python scraper.py' tanpa perlu login lagi.\n")
        
        context.close()

if __name__ == "__main__":
    open_manual_login()
