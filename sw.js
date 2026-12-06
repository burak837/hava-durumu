const CACHE_NAME = "model-analiz-v1";
const ASSETS = ["./", "./index.html", "./manifest.json"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE_NAME).then((c) => c.addAll(ASSETS)));
});

self.addEventListener("fetch", (e) => {
  if (e.request.url.includes("open-meteo.com")) return;
  e.respondWith(caches.match(e.request).then((r) => r || fetch(e.request)));
});