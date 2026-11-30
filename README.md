# cnc-simulator

Gradio uygulaması (Render'da çalışacak şekilde ipynb'den dönüştürüldü).

## Kendi bilgisayarında çalıştırma (çok daha hızlı)
1. python.org'dan Python 3.11 veya 3.12 kur (Windows: "Add python.exe to PATH" kutusunu işaretle).
2. Zip'i bir klasöre aç.
3. Windows: `baslat_windows.bat` dosyasına çift tıkla. macOS/Linux: `bash baslat_mac_linux.sh`.
   İlk açılışta paketler bir kez kurulur (birkaç dakika). Tarayıcı http://127.0.0.1:7860 adresinde kendiliğinden açılır.
   Yerelde şifre sorulmaz (APP_USER / APP_PASSWORD tanımlı değilse).

## Render'a yükleme
1. Bu klasörü GitHub'a yükle.
2. Render → New → Web Service → repoyu seç.
3. Build Command: `pip install -r requirements.txt && python warmup.py`  |  Start Command: `python app.py`
   (veya New → Blueprint ile `render.yaml` kullan).
4. Environment sekmesinde `APP_USER` ve `APP_PASSWORD` değişkenlerini tanımla (sayfa açılırken bu kullanıcı adı/şifre istenir).
