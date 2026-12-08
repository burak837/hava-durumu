const CACHE_NAME = "hava-pwa-v3";
const STATIC_ASSETS = [
  "./",
  "./index.html",
  "./manifest.json"
];

// Kurulum: Temel uygulama dosyalarını önbelleğe al
self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS))
  );
});

// Etkinleştirme: Eski sürümlerin önbelleklerini temizle
self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((key) => key !== CACHE_NAME)
          .map((key) => caches.delete(key))
      )
    ).then(() => self.clients.claim())
  );
});

// İstek Yakalama: API ve JSON verilerini her zaman ağdan çek, arayüzde ağ öncelikli çalış
self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);

  // Dış API'ler ve canlı AI JSON dosyaları Service Worker önbelleğine alınmaz
  if (
    url.origin !== self.location.origin ||
    url.pathname.endsWith(".json")
  ) {
    return;
  }

  // Arayüz dosyaları için Network-First (Ağ öncelikli, çevrimdışıyken önbellek)
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.status === 200) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
        }
        return res;
      })
      .catch(() => caches.match(req))
  );
});

// index.html içindeki "Güncelle" butonundan gelen komutu dinle
self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    self.skipWaiting();
  }
});