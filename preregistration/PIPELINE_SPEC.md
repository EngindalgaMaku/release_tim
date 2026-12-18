# Kalibre Muayene Hattı — Teknik Şartname (taslak v0.5, 27 Kasım 2026)

**Amaç:** Makalenin yöntem bölümünün ve yazılımın tek referansı. Her adım: tanım → formül → varsayım → doğrulama deneyi → bilinen sınırlama. Bir adım ancak doğrulama deneyi yapılmışsa "kesin" sayılır.
**Durum etiketleri:** ✅ uygulandı ve doğrulandı · 🔶 uygulandı, doğrulama eksik · ☐ tasarlandı, uygulanmadı.
**Gözden geçirme:** Bu belge en az üç turda gözden geçirilir (tasarım → E15b/E21/E22 sonuçları → makale yazımı öncesi). Her turun değişiklikleri §9'da kaydedilir.

---

## 0. Temel ilke
- Kusurlu örnek **hiçbir aşamada** kullanılmaz (kusurlar öngörülemez). Model eğitilmez.
- Hat başına girdi: aynı üretim koşulunda toplanmış **N_g + N_h normal görüntü** (varsayılan 50 + 30) ve ürün adı (metin istemleri için).
- Kural her ürün/dedektör için aynıdır; eşiğin **sayısal değeri** hatta özeldir ve o hattın normallerinden hesaplanır.

## 1. Skorlar (Aşama 1 — ucuz kapı) 🔶
Her görüntü x için:
- **VLM skoru:** s_v(x) = α·(1 − cos(e(x), ē_N)) + (1 − α)·(cos(e(x), t_anom) − cos(e(x), t_norm)), α = 0.3; e = SigLIP2 B/16 görüntü gömmesi, ē_N = kapı bankası prototipi, t_* = istem ortalamaları.
- **LR skoru:** s_l(x) = max_patch ortalama-k-NN kosinüs uzaklığı (DINOv3 B/16, 320 px, k = 5) kapı bankasına.
- **Kalibrasyon skorları (LOO):** banka görüntüsü i için aynı skorlar, i bankadan çıkarılarak hesaplanır.
- **Birleşik kapı:** g(x) = z_v(x) + z_l(x), z_·(x) = (s_·(x) − μ̂_·) / σ̂_·; μ̂, σ̂ yalnız LOO kalibrasyon skorlarından.

**Varsayım A1:** Kalibrasyon ve test normalleri aynı dağılımdan, değiştirilebilir (exchangeable).
**Bilinen asimetri:** LOO skorları N_g − 1 referansla, test skorları N_g referansla hesaplanır → test normal skorları biraz düşük çıkar (FAR teoriye göre hafif muhafazakâr). Ayrıca μ̂, σ̂ aynı kalibrasyon kümesinden kestirildiği için tam değiştirilebilirlik yaklaşıktır. → **Doğrulama:** 20 seed deneysel FAR'ın analitik dağılımla uyumu (§3). Durum: MVTec/VisA/KSDD2'de fark < 1 SD ✅; kayma altında bozuluyor (§6).

## 2. Eşik ✅
**Birincil kural (26 Kasım'dan itibaren):** τ = X₍⌈(N_g+1)q⌉₎, LOO kalibrasyon skorlarının split-conformal sıra istatistiği; q = 0.90 → N_g = 50'de 46. sıra; değiştirilebilirlik altında E[FAR] = (N−k+1)/(N+1) = %9.80 ≤ 1 − q. Kod: `cascade_core.calib_threshold(cal, q, 'conformal')`.
**Karşılaştırma kuralı:** doğrusal enterpolasyonlu kantil (numpy varsayılanı; 26 Kasım öncesi sonuçlar), E[FAR] = %11.57.
Karar: g(x) ≤ τ → "normal" (Aşama 2 çalışmaz); g(x) > τ → "şüpheli" → Aşama 2.

## 3. Yanlış alarm oranının ölçüm modeli (Type B) ✅
Doğrusal kantil, kesirli sıra r = (N − 1)q + 1 noktasında sıra istatistiğine karşılık gelir. A1 altında, dağılımdan bağımsız olarak:
- FAR = 1 − F(τ) ~ Beta(a, b), a = N − r + 1, b = r.
- E[FAR] = a / (N + 1), SD[FAR] = √(ab / ((N + 1)²(N + 2))).
- **N = 50, q = 0.90:** E = %11.57, SD = 4.44 pp (makale bütçesindeki 4.40 pp ile uyumu yazım öncesi teyit edilecek — yuvarlama/yaklaşım farkı).
- **Gözlenen FAR'ın öngörülen yayılımı:** hücre başına n_t test normaliyle Var = Var_Beta + E[FAR(1−FAR)]/n_t (binom bileşeni). E21: VisA'da gözlenen 11.5 ± 6.3 vs öngörülen 11.6 ± 5.8 ✅; N = 10–50 taramasında da uyumlu ✅. MVTec (+2.4 pp) ve KSDD2 (+1.7 pp) ortalama fazlalığı = kalibrasyon→test aktarım sapması (sistematik; GUM bütçesinde ayrı kalem).

| N | 30 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| E[FAR] (%) | 12.58 | 11.57 | 10.79 | 10.40 | 10.20 |
| SD (pp) | 5.86 | 4.44 | 3.07 | 2.15 | 1.51 |

**Tasarım formülleri (uygulayıcı için):**
- *Kaç normal görüntü gerekir?* SD ≈ √(p(1 − p)/(N + 2)) → hedef ±d hassasiyet için N ≈ p(1 − p)/d² − 2. Örnek: p = 0.10, d = 2 pp → N ≈ 223.
- *Split-conformal sırası:* τ = X₍⌈(N+1)q⌉₎ → E[FAR] ≤ 1 − q (N = 50, q = 0.9: sıra 46, E = %9.80, SD = 4.12 pp). E21'de ortalama FAR'ı hedefe en yakın getiren yöntem (VisA 9.9). **Birincil kural (26 Kasım, yazar kararı).**
- *Üst sınırlı eşik (PAC):* P(FAR > p_max) ≤ δ olacak en küçük sıra (p_max = 0.15, δ = 0.1 → N = 50'de sıra 47). E21: ihlal olasılığını düşürür (KSDD2 0.00), recall maliyeti ~5 pp. ✅

**Type A (banka örneklemesi):** aynı test kümesinde 20 ayrık banka tohumu arasındaki FAR yayılımı ✅.
**Sistematik (kalibrasyon transferi):** §6.

## 4. Aşama 2 (pahalı dedektör) 🔶
Dedektörden bağımsız arayüz: d(x) ∈ ℝ (yüksek = anomali) + isteğe bağlı piksel haritası, yalnız N_h normalden kurulan bankaya karşı.
- Örnek 1: DINOv3 B/16, 512 px, patch k-NN (k = 5), coreset 12000 ✅ (mevcut).
- Örnek 2: AnomalyDINO (resmî kod; 8× döndürme, PCA maskesi, en üst %1 ortalaması) ☐ E15b.
**Not:** Kapı bankası (N_g) ile Aşama 2 bankası (N_h) ayrıktır; kapının kalibrasyonu Aşama 2'den etkilenmez.

## 5. Karar ve sıralama ✅ (karar kuralı makalede açık yazılacak — E18)
- **Karar:** "kusurlu" = kapıyı geçen VE Aşama 2'de kendi kalibre eşiğini geçen (☐ E18: ikinci eşik tanımı, recall/FAR raporu). Şu an raporlanan: kapı çalışma noktası recall/FAR.
- **Sıralama (AUROC için, "strict"):** kapıyı geçenler 10⁶ + z_d (26 Kasım'dan itibaren birincil; füzyonlu 10⁶ + z_v + z_d ablasyon), geçmeyenler g ile; kapıyı geçmeyen hiçbir görüntü geçenin üstüne çıkamaz. Füzyonun katkısı 2. aşamaya bağlı: AnomalyDINO'da anlamsız, DINOv3-HR'de MVTec/VisA'da anlamlı (+0.3–0.6 pp; plan §2.17).
- **Ödünleşim:** kapıyı geçemeyen kusur, Aşama 2 ne kadar iyi olursa olsun kaçar → kapı recall'u doğruluğa tavan koyar (E15c).

## 6. Kayma ve izleme 🔶 / ☐
- **Bulgu (E8, MVTec AD 2):** aydınlatma kaymasında FAR kalibrasyon değerinin ~3–4 katı; kategoriye göre %0–%100 ✅ (A3: kategori tablosu ☐).
- **İzleme kuralı (🔶 E22, plan §2.18 — büyük kaymalarda çalışıyor; güç N ile sınırlı, tek yönlü):** Kusurlar nadir olduğundan üretim akışındaki işaretleme oranı f̂ ≈ FAR (etiketsiz gözlenebilir). W görüntülük pencerede işaretli sayı K için, kalibrasyon belirsizliğini de içeren **beta-binom** dağılımı (Beta(a, b) karışımlı binom) altında üst kontrol limiti UCL_δ; K > UCL_δ → "kalibrasyon geçersiz, yeniden kalibre et".
- **Yeniden kalibrasyon:** yeni koşulda N_g normal toplanır, §1–§3 tekrarlanır.
- **Bilinen karışıklık:** kusur patlaması da f̂'yi artırır → alarm her iki durumda da muayene açısından doğru tepkidir; ayrım operatöre bırakılır.
- **Doğrulama (E22, GPU'suz):** MVTec AD 2'de koşul başına akış simülasyonu → tespit gecikmesi (görüntü sayısı), yanlış alarm oranı (kaymasız `val_regular`'da), W ve δ duyarlılığı.

## 6b. Kalibrasyon aktarım sapması: modelleme ve düzeltme (🔶 E24 — Adım 1–2 yapıldı, sonuçlar plan §2.23; Adım 3 ☐)

**Problem.** Eşik, eğitim kümesindeki normallerden (LOO) kalibre ediliyor; sahadaki normaller (test normalleri) bunlarla tam aynı dağılımdan gelmiyor. Gözlenen FAR, teorinin (conformal: %9.80) MVTec'te +2.5–4 pp, KSDD2'de +1–2 pp üstünde; VisA'da fark yok (§3, E21). Bu sapma sistematik (rastgele değil); GUM dilinde düzeltilmesi ya da bütçeye ayrı kalem olarak girmesi gereken bir **bias**.

**İki zıt yönlü bileşen.** (i) LOO asimetrisi: kalibrasyon skorları N−1 referansla, test skorları N referansla hesaplanır → test normal skorları biraz düşer → FAR'ı teorinin *altına* çeker. (ii) Dağılım kayması (eğitim ↔ saha normalleri) → FAR'ı *üstüne* çeker. Gözlenen fazlalık bu ikisinin farkıdır; asıl kayma gözlenenden biraz büyük olabilir.

### Adım 1 — Tanımlama (betimsel, düzeltme değil)
Her (kategori, seed) hücresinde:
- **δ** = medyan(z(test normalleri)) − medyan(z(kalibrasyon skorları)); z kalibrasyon skorlarından. Pozitif δ = saha normalleri kalibrasyondan "daha anormal" görünüyor.
- **Fazlalık** Δ = gözlenen FAR − %9.80.
- Raporlanan: kategori bazında δ ve Δ (fazlalık birkaç kategoride mi toplanıyor?), δ ile Δ arasındaki ilişki (tek bir kayma sayısı fazlalığı açıklıyor mu?).
- **Dikkat:** δ test normallerinden hesaplandığı için bu adım yalnız betimseldir; düzeltme yöntemi olarak kullanılmaz (döngüsel olur).

### Adım 2 — Düzeltme: sahadan küçük bir doğrulama kümesi (asıl deney)
Senaryo: hat kurulduktan sonra sahadan **M normal görüntü** toplanır (etiketli: "bunlar normal"). Deneyde test normalleri her tekrarda rastgele ikiye bölünür: **V** (M görüntü, doğrulama) ve **E** (kalan normaller, değerlendirme). Kusurlu test görüntüleri yalnız recall için kullanılır.

Karşılaştırılan eşik kuralları (hepsi q = 0.9):
| Kod | Kural | Ne yapar |
|---|---|---|
| R0 | Düzeltme yok | Mevcut conformal eşik (yalnız kalibrasyon skorları) |
| R1 | Kayma düzeltmesi | τ' = τ + δ̂_V, δ̂_V = medyan(z(V)) − medyan(z(kalibrasyon)) |
| R2 | Birleşik conformal | Kalibrasyon ∪ V üzerinde conformal sıra (N + M skor) |
| R3 | Yalnız saha conformal | Yalnız V üzerinde conformal sıra; M ≥ 9 gerektirir (q = 0.9) |

Taranan M: 0, 5, 10, 20, 30 (veri setinin izin verdiği kadar). Her hücrede 20 rastgele bölme.
**Ölçütler (sonuç görülmeden sabitlendi):** E üzerindeki FAR'ın ortalaması, SD'si, hedefe (%9.80) göre RMSE, P(FAR > %15); recall (maliyet). **Birincil ölçüt RMSE**; her M için en düşük RMSE'li kural "önerilen" olarak raporlanır, hepsi tabloda kalır.
**Beklenen ödünleşim (hipotez):** R0 sapmalı ama kararlı; R3 sapmasız ama küçük M'de çok oynak; R1/R2 arada. Bu "kalibrasyon verisinin kaynağı: sapma ↔ varyans" ödünleşimi makalenin ölçüm katkısının çekirdeği olur.

Veri setleri ve sınırları:
- **KSDD2:** 894 test normali → ana deney (M = 30'da bile E ≈ 860).
- **VisA:** kategori başına ~100 normal → yeterli.
- **MVTec:** kategori başına ~31 normal (toothbrush 12) → M ≤ 20, E küçük, sonuç gürültülü; açıkça belirtilir.
- **MVTec AD 2:** (a) regular koşul (23–58 normal); (b) **kayma senaryosu:** V kaymalı koşuldan alınır → "yeni koşulda az sayıda görüntüyle yeniden kalibrasyon" (koşul başına 4–12 normal; yalnız küçük M).
- Dedektörler: birleşik kapı, AnomalyDINO-448 (`all`), DINOv3-HR — çerçeve dedektörden bağımsız sunulur.

### Adım 3' ve kontrol — W1 / W2 (27 Kasım 23:20; ölçütler sonuç görülmeden yazıldı)
**W1 — döngüsel olmayan bütçe kapanma testi.** Her (kategori, seed) hücresinde test normalleri her tekrarda rastgele iki yarıya bölünür: **A** (sapma kestirimi) ve **B** (değerlendirme); 20 tekrar. Kural R0 (düzeltme yok).
- Sapma yalnız A'dan kestirilir: b̂ = ortalama FAR_A − %9.80 (veri seti × dedektör düzeyinde, tüm hücrelerin A yarıları üzerinden).
- Öngörülen RMSE_B = √(SD_Beta(5,46)² + ortalama binom_B + b̂²); gözlenen RMSE_B = B yarılarındaki FAR'ın %9.80'e göre RMSE'si. Oran = gözlenen / öngörülen.
- Belirsizlik: oran için %95 GA, kümeli bootstrap (kategori yeniden örneklenir, kategori içindeki tüm seed ve tekrarlar birlikte; tek kategorili KSDD2'de seed yeniden örneklenir), 2000 tekrar.
- **Kabul ölçütü (önceden):** bütçe "kapanır" ⇔ oranın %95 GA'sı 1'i içerir **ve** nokta tahmini [0.80, 1.25] aralığında.
- **İkincil (sonuç sonrası fikir olarak etiketli):** sapma kategori düzeyinde kestirilir (b̂_k, kategori k'nin A yarılarından); öngörülen MSE kategori düzeyinde hesaplanıp birleştirilir. Amaç: MVTec'teki kapanmama kategoriye özgü sapmadan mı kaynaklanıyor? Bu satır makalede "sonuçlardan sonra önerildi" diye beyan edilir.

**W2 — "saha verisi mi, daha çok veri mi?" kontrolü.** Aynı toplam kalibrasyon boyutunda (N = 50) karşılaştırma:
- R0: 50 kaynak (kalibrasyon) skoru.
- R2-eşit: rastgele 50 − M kaynak skoru + M saha (V) skoru → conformal sıra (N = 50).
- R2: 50 kaynak + M saha (N = 50 + M) — mevcut kural, karşılaştırma için.
- M ∈ {5, 10, 20, 30}; aynı V/E bölmeleri; ölçüt RMSE (hedef %9.80) ve ortalama FAR.
- **Yorum kuralı (önceden):** R2-eşit, R0'dan düşük RMSE ve hedefe daha yakın ortalama veriyorsa kazanç "saha verisinden"; R2-eşit ≈ R0 ve R2 < R0 ise kazanç "daha çok veriden". (Not: kapıda z-normalizasyonu 50 kaynak skorunun tamamından kalır; yaklaşıklık olarak beyan edilir.)

### W3 — Sahada kural seçimi: ÖN KAYIT (28 Kasım 03:10; kod yazıldı ama ÇALIŞTIRILMADI; yazar commit ettikten sonra çalıştırılır)
**Neden:** E24 gösterdi ki en iyi düzeltme sapmanın büyüklüğüne bağlı (küçük sapma → R2; belirgin sapma → R1) ve W7 gösterdi ki güçlü kaymada eşik düzeltmesi recall'u çökertiyor. Sahada sapma bilinmez; elimizde yalnız kalibrasyon skorları (N = 50) ve M doğrulanmış saha normali (V) var, kusurlu görüntü yok. Kural yalnız bunları kullanabilir.

**Kural S (parametreler veriye bakılarak ayarlanmadı; geleneksel değerler):**
1. δ̂ = (medyan(V) − medyan(kal)) / SD(kal).
2. Tek yönlü Mann–Whitney U testi, H1: V skorları kalibrasyon skorlarından büyük; α = 0.05 (normal yaklaşım, süreklilik düzeltmeli).
3. Karar:
   - Test anlamlı değil → **R2** (kalibrasyon ∪ V, conformal).
   - Test anlamlı ve δ̂ < δ_max → **R1** (τ + medyan(V) − medyan(kal)).
   - Test anlamlı ve δ̂ ≥ δ_max → **YENİDEN REFERANS alarmı** (eşik düzeltmesi yetmez; yeni koşulda referans bankası kurulmalı). Ara eşik olarak R1 uygulanır, ama hat "alarm" olarak sayılır.
   - δ_max = 1.0 SD. Gerekçe (veriden değil): Gauss yaklaşımıyla 1 SD'lik kayma q = 0.9 eşiğinde FAR'ı %10'dan ~%39'a çıkarır (~4×); bunun üstündeki kaymalarda kusur skorlarının da kaydığı ve eşik düzeltmesinin ayırt etme gücünü kurtaramayacağı varsayılır.
4. **Beyan:** Kural ve δ_max, E24/W7 sonuçları görüldükten sonra yazıldı; hiçbir parametre bu sonuçlara uydurulmadı. Duyarlılık için δ_max ∈ {0.5, 1.5} ikincil olarak raporlanır.

**Değerlendirme (önceden):** Senaryolar: 4 veri seti × 3 dedektör, kaymasız havuz (MVTec AD 2'de regular), M ∈ {5, 10, 20, 30}; MVTec AD 2 kayma koşulları (overexposed, underexposed, shift_1–3; shift_4 dipnot), M ∈ {2, 4, 6}. Her (hücre, bölme) bir hat; 20 bölme; V/E bölmesi E24 ile aynı yöntem.
- **S1 (FAR):** Kaymasız senaryolarda S'nin RMSE'si, (veri seti × dedektör × M) hücrelerinin en az %75'inde R0'ın RMSE'sinden küçük veya eşit.
- **S2 (recall):** Kaymasız senaryolarda S'nin ortalama recall maliyeti (R0'a göre) ≥ −2 pp (her veri seti × dedektör için).
- **S3 (alarm doğruluğu):** Kaymasız senaryolarda yeniden referans alarm oranı ≤ %5; güçlü kayma koşullarında (shift_1–3) M = 4'te alarm oranı ≥ %80. over/underexposed için hedef yok (yalnız raporlanır).
- Raporlama: her hücre için S'nin FAR [GA], RMSE [GA], recall maliyeti [GA], R1/R2/alarm seçim oranları; kümeli bootstrap (kategori; KSDD2'de seed), 2000 tekrar.
- Sonuç ne çıkarsa çıksın üç ölçüt de raporlanır; başarısız olan ölçüt için kural değiştirilmez, başarısızlık yazılır.

**Kod:** `scripts/analyze_e24_selection_rule.py` (bu ön kayıtla birlikte commit edilir; commit'ten önce çalıştırılmaz).
**Çalıştırma öncesi düzeltme (28 Kasım 03:20, kod hiç çalıştırılmadan):** ilk taslakta kayma ızgarası {4, 6, 9} ve S3 M = 9'daydı; koşul başına kategori başına 4–12 normal ve E için en az 5 görüntü gerektiğinden M = 9'da hiçbir kategori uygun değil (M = 6'da 2, M = 4'te 4 kategori). Izgara {2, 4, 6}, S3 M = 4 olarak düzeltildi. Kayma sonuçları yalnız 4 kategoriye dayandığı için geniş aralıklı olacak; G2 (yapay kayma) asıl sınamadır.

### Adım 3 — Belirsizlik bütçesine ekleme
Seçilen kural için kalan sapma ve onun M'ye bağlı belirsizliği bütçeye ayrı kalem olarak girer: u²(FAR) = u²_TypeB(N) + u²_bias(M) + u²_binom(n_t). u_bias(M), Adım 2'deki bölmelerden ampirik olarak kestirilir.

### Bağlantılar ve sınırlamalar
- **E22 ile aynı mekanizma:** Faz I izleme (kurulum sonrası alıştırma dönemi) = doğrulama kümesi V. Makalede tek fikir: "sahadan M normalle doğrula, sonra izle".
- Garanti: R3 saha dağılımına göre conformal garantiyi korur (V ve E değiştirilebilir); R1/R2'nin teorik garantisi yok, ampirik değerlendirilir.
- Literatür (L1'de doğrulanacak, doğrulanmadan metne girmez): kayma altında conformal yöntemler (ağırlıklı conformal, değiştirilebilirlik dışı conformal, uyarlanır conformal).
- GPU gerekmez; tüm skorlar kayıtlı.

## 6c. G2 — Kontrollü yapay kayma deneyi (tasarım 28 Kasım 09:00 — yazar onayı bekliyor; analiz ölçütleri veri görülmeden commit edilecek)

**Amaç:** MVTec AD 2'deki kayma bulgularını (W7: eşik düzeltmesi FAR'ı geri getirir ama recall'u çökertir; W3: 4 saha görüntüsü güçlü kaymayı güvenilir tanıyamaz) yüzlerce normal görüntüyle, kaymanın türü ve şiddeti kontrol edilerek sınamak.

**Veri:** VisA (12 kategori; kategori başına 50–101 test normali) ve KSDD2 (894 test normali, 110 kusurlu). Referans ve kalibrasyon mevcut düzenle aynı (eğitim normalleri, 50 kapı + 30 2. aşama, LOO).

**Bozmalar** (yalnız test görüntülerine, okumadan hemen sonra, uint8 görüntü üzerinde, deterministik):
| Kod | Tür | Seviyeler | Fiziksel karşılığı |
|---|---|---|---|
| gain | Parlaklık çarpanı (kırpılarak) | 0.6, 0.8, 1.25, 1.5 | Pozlama / ışık şiddeti |
| gamma | Gamma eğrisi | 0.7, 1.4 | Kamera tonlama / ışık eğrisi |
| blur | Gauss bulanıklığı (σ, piksel) | 1, 2 | Odak kayması |
| noise | Eklenen Gauss gürültüsü (σ = 5/255, görüntü yoluna bağlı sabit tohum) | 1 seviye | Sensör gürültüsü |
Toplam 9 koşul + bozulmamış kontrol (mevcut skorlar).

**Kollar:**
- **Kol 1 — eşik düzeltmesi:** referans/kalibrasyon bozulmamış, test bozulmuş (sahada koşul değişti). Kurallar R0, R1, R2, R3, S; M taraması (KSDD2: 4, 10, 20, 50, 100; VisA: 4, 10, 20, 40).
- **Kol 2 — yeniden referanslama:** referans + kalibrasyon da aynı bozmayla (yeni koşulda bankayı baştan kurmak). Yalnız 3 güçlü koşulda: gain 0.6, gain 1.5, blur 2.

**Dedektörler:** birleşik kapı, DINOv3-HR (`run_cascade_final.py`), AnomalyDINO-448 `all` (`run_cascade_ad_stage2.py`). PatchCore (G3) eklenince aynı koşullar.
**Seed:** 0–4 (5 seed; maliyet nedeniyle).

**Uygulama (28 Kasım 09:40, yazıldı; smoke testi bekliyor):** `perturb.py` (ortak bozma modülü + öz-test), `cascade_core.read_image` kancası, `run_cascade_final.py` (`--perturb`, `--perturb_ref`, `--resume`, `--no_pixel`, `--out_suffix`), `run_cascade_ad_stage2.py` (`--perturb`, `--perturb_ref`, `--out_suffix`), kuyruk yöneticisi `run_g2_family.py` (`status` / `smoke` / `run [--max_hours] [--only]`; 48 bağımsız iş; Ctrl+C ile durdur, tekrar çalıştırınca kaldığı yerden). Smoke: (1) bozma öz-testi, (2–3) bozmasız eşdeğerlik — yeni çıktılar mevcut VisA/candle seed 0 skorlarını birebir üretmeli, (4) kısa bozmalı koşu (bellek/süre). İlk tasarım notu: iki mevcut scripte `--perturb <kod:seviye>` (yalnız test) ve `--perturb_ref` (referans/kalibrasyon da) bayrakları; çıktı klasörü `_pert-<kod><seviye>[_ref]` ekiyle. Bozma fonksiyonu iki scriptte aynı (ortak modül), birim testle (aynı görüntüde iki yol aynı sonucu vermeli) doğrulanır. Hesap yolları değişmez.

**Maliyet tahmini (ölçülecek):** VisA kapı+HR koşul başına ~10 dk; AnomalyDINO VisA koşul başına ~30–40 dk; KSDD2 AnomalyDINO koşul başına ~1–1.5 saat (büyük banka). Toplam kabaca 15–20 saat GPU → 2–3 gece; her koşul ayrı komut, `--resume` ile kesilebilir. Öncelik sırası: (1) VisA tüm dedektörler, (2) KSDD2 kapı + HR, (3) KSDD2 AnomalyDINO, (4) Kol 2.

**Analiz soruları (ölçütler veri görülmeden ayrı ön kayıtla commit edilecek):**
- Q1: FAR(R0) bozma şiddetiyle nasıl artıyor; δ (saha kayması) FAR fazlalığını öngörüyor mu?
- Q2: Eşik düzeltmesinin (R1/S) recall maliyeti δ ile nasıl büyüyor; W7 bulgusu güçlü örneklemle doğrulanıyor mu?
- Q3: Yeniden referanslama (Kol 2) FAR'ı ve recall'u bozulmamış düzeye geri getiriyor mu?
- Q4: Kural S'nin güçlü kaymayı tanıma oranı M ile nasıl artıyor; ≥ %80 için gereken M?

### G2 analizi — ÖN KAYIT (28 Kasım 09:20; analiz kodu `scripts/analyze_g2.py` yazıldı, ÇALIŞTIRILMADI; yazar commit ettikten sonra çalıştırılır; G2 skorlarına bu commit'ten önce bakılmaz)
**Birimler:** hücre = (veri seti, dedektör, koşul, kol); her hücrede (kategori, seed) satırları, seed 0–4. **Temiz referans:** aynı (kategori, seed) için bozulmamış mevcut skorlar. Eşik: conformal, q = 0.9, N = 50 (kol 1: temiz kalibrasyon; kol 2: bozulmuş kalibrasyon). Aralıklar: kümeli bootstrap (kategori; KSDD2'de seed), 2000 tekrar. Dedektör skorları: kapı g = z_v + z_l; HR d; AnomalyDINO d_all. Sınıflandırma ölçütü: görüntü AUROC (dedektörün kendi skoru, kapı için g).
**Tanımlar:** δ = (medyan(bozulmuş test normalleri) − medyan(kal)) / SD(kal); FAR = bozulmuş test normallerinde eşiği aşan oran; recall = bozulmuş kusurlularda; **Δrecall_temiz** = recall(kural, bozulmuş) − recall(R0, temiz) (aynı kategori/seed); **ΔAUROC** = AUROC(bozulmuş) − AUROC(temiz).

- **Q1 (konum kayması modeli; betimsel):** FAR_öngörü = ortalama 1[kal + δ·SD(kal) > τ] (kalibrasyon dağılımının δ kadar kaydırılması). Ölçüt: kol 1 hücrelerinin ≥ %75'inde |FAR_gözlenen − FAR_öngörü| ≤ 5 pp ise "konum kayması modeli yeterli". (δ test normallerinden hesaplandığı için bu bir öngörü testi değil, modelin şekil yeterliliği testidir; böyle raporlanır.)
- **Q2 (eşik düzeltmesi ayırt etme gücünü kurtarır mı?):** kol 1, |δ| ≥ 1 olan hücreler. Hipotez H2: bu hücrelerde ΔAUROC < 0 (GA sıfırın altında) ve R1 ile M = 20'de Δrecall_temiz < 0 (GA sıfırın altında). Ölçüt: |δ| ≥ 1 hücrelerinin ≥ %75'inde ikisi de sağlanırsa "eşik düzeltmesi güçlü kaymada ayırt etme kaybını kurtaramaz" doğrulanır. Ayrıca tüm kol 1 hücrelerinde δ ile R1 Δrecall_temiz arasında Spearman korelasyonu (beklenen yön: negatif) raporlanır.
- **Q3 (yeniden referanslama):** kol 2 hücreleri. Ölçüt (her hücre için): ortalama FAR ∈ [%6.8, %12.8] (hedef ± 3 pp) **ve** Δrecall_temiz GA alt sınırı ≥ −5 pp. Hücrelerin ≥ %75'i geçerse "yeniden referanslama FAR'ı ve tespiti büyük ölçüde geri getirir".
- **Q4 (kaymayı tanımak için gereken M):** kol 1; kural S (W3 ile aynı, δ_max = 1.0); M ızgarası VisA {4, 10, 20, 40}, KSDD2 {4, 10, 20, 50, 100}. |δ| ≥ 1 hücrelerinde alarm oranının M ile değişimi ve alarm ≥ %80 için en küçük M raporlanır (betimsel, geçme/kalma yok). Ek: temiz veride (bozmasız) S'nin alarm oranı ≤ %5 (W3 S3a'nın tekrarı).
- **Hücre seçimi kuralı:** |δ| ≥ 1 sınıflaması her hücrenin kendi ortalama δ'sına göre yapılır; koşul listesi önceden sabit (9 koşul + 3 ref), sonradan hücre eklenmez/çıkarılmaz. Henüz bitmemiş hücreler "eksik" olarak raporlanır; ölçütler yalnız tamamlanmış hücreler üzerinden hesaplanır ve kaç hücreye dayandığı yazılır.
- **Ara bakışlar:** Aile tamamlanmadan analiz birkaç kez çalıştırılabilir (yazar isteği); ölçütler değişmez, her çalıştırmada aynı kurallar uygulanır. Nihai karar yalnız tüm 48 iş bitince.

**G2 ön kayıt eki (28 Kasım 12:50; MVTec G2 verisi henüz üretilmedi):** Yazar isteğiyle MVTec AD (15 kategori) kuyruğun sonuna eklendi: 9 koşul, önce kapı + HR, sonra AnomalyDINO; kol 2 yok; M ızgarası {4, 10, 20} (kategori başına 12–60 test normali). Q1–Q4 kuralları **aynen** uygulanır ama MVTec ölçütleri **ayrı grup** olarak raporlanır; VisA + KSDD2'nin ön kayıtlı hükmü MVTec'ten etkilenmez. MVTec'te az test normali nedeniyle aralıkların geniş olacağı önceden beyan edilir. Ayrıca analiz kodu ön kayıtla uyum için düzeltildi: kısmi (henüz bitmemiş) hücreler ölçütlere katılmaz (ilk sürüm katıyordu).

## 6d. G3 — ek dedektörler: PatchCore ve PaDiM (ÖN KAYIT, 28 Kasım 17:55; commit'ten önce G3 skoru üretilmez)
**Amaç:** Ölçüm çerçevesinin (conformal eşik, FAR belirsizliği, aktarım sapması, izleme) tek bir model ailesine özgü olmadığını göstermek. Seçim ölçütü "en yüksek doğruluk" değil, **skor yapısı çeşitliliği**dir: VLM benzerliği (kapı), yama kNN (DINOv3-HR, AnomalyDINO, PatchCore), yama başına Gauss / Mahalanobis (PaDiM).
**Ortak protokol (mevcut dedektörlerle aynı):** veri setleri MVTec AD, VisA, KSDD2; 20 seed; aynı permütasyonlar (50 kapı + 30 stage-2 normali; toothbrush 50 + 10); dedektör bankası = 80 normal (AnomalyDINO `all` ile aynı); kalibrasyon skorları **LOO** (puanlanan normal bankadan çıkarılır); eşik conformal q = 0.9, sıra 46. Skorlar seed başına kaydedilir (`d_te`, `d_cal`). Hiperparametre ayarı yapılmaz; ayarlar aşağıda sabitlenir, test skorlarına bakılarak değiştirilmez.
**PatchCore:** mevcut `scripts/run_patchcore_anomalib.py` ayarı aynen: WRN-50-2, layer2 + layer3, 256 px, K-Center-Greedy coreset oranı 0.1, görüntü skoru anomalib varsayılanı. LOO: coreset 80 normalin tamamından bir kez kurulur; bir normal puanlanırken coreset'teki o görüntüden gelen yamalar dışlanır (yaklaşık LOO; makalede böyle beyan edilir).
**PaDiM:** anomalib `PadimModel`, layer1–3, 256 px (mevcut `scripts/run_padim_anomalib.py` ayarı). Rastgele özellik alt kümesi seçimi seed'e bağlanır. LOO: yama başına ortalama ve kovaryans, puanlanan normal çıkarılarak kapalı formda (rank-1 güncelleme) yeniden hesaplanır.
**KARAR (yazar, 28 Kasım 17:53):** PaDiM omurgası **ResNet18** (anomalib varsayılanı, mevcut script ve SIU dönemi sonuçlarıyla aynı). Gerekçe: amaç doğruluk değil skor yapısı ve omurga çeşitliliği; PatchCore WRN-50 ile farklı omurga. Bilinen zayıflık (MVTec N=50 görüntü AUROC 86.54; PaDiM makalesinin en iyi ayarı WRN-50'dir) makalede açıkça beyan edilir; çerçevenin zayıf bir dedektörde de sınanması ayrıca bilgi verir.
**Ortam notu (30 Kasım 08:53, koşudan önce):** G3, `anaconda3/envs/anomaly` ortamında çalışır: anomalib 2.7.1, torch 2.7.1+cu118 (kurulum torch'u değiştirmedi). Eski PaDiM/PatchCore sonuçları silinmiş `zeroshot` ortamında, büyük olasılıkla başka bir anomalib sürümüyle üretilmişti; G3 onlarla karşılaştırılmaz, yalnız kendi ön kayıtlı protokolüyle değerlendirilir.
**Kapsam:** önce temiz protokol (E24 ve bütçe analizleri bu dedektörler için de tekrarlanır). G2 bozma ailesine eklenmeleri ayrı bir karardır; bu taslakta yoktur.
**Önceden beyan:** Bu dedektörlerin doğruluğu mevcutlardan düşük çıkabilir; bu makalenin iddiasını etkilemez, çünkü iddia doğruluk değil, çerçevenin dedektörler arası davranışıdır. Sonuçlar hangi yönde çıkarsa çıksın raporlanır.

## 6e. G1 — LOO yerine ayrık (disjoint) split-conformal kontrolü (ÖN KAYIT, commit 8743108, 29 Kasım ~17:30; G1 analizi bu commit'ten sonra çalıştırılır)
**Soru (hakem B-4):** Kalibrasyon skorları LOO ile hesaplandığında (puanlanan normal bankadan çıkarılır; 49'a karşı 50 komşu) split-conformal garanti tam değildir. LOO'nun FAR'ı pratikte ne kadar değiştirdiği ölçülür.
**Hangi skorlar LOO kullanıyor:** kapının iki bileşeni (VLM: referans ortalaması kendini dışlar; LR kNN: kendi yamaları dışlanır) ve AnomalyDINO `all` (bankada 80 normal). DINOv3-HR zaten ayrık (banka 30 HR normali, kalibrasyon 50 kapı normali); G1 kapsamı dışı.
**G1a — AnomalyDINO (yeni koşu gerekmez):** mevcut temiz skor dosyalarında iki varyant da kayıtlı: `disjoint` (banka 30, kalibrasyon 50, LOO yok) ve `all` (banka 80, LOO). Not: bu iki varyantın FAR'ları daha önce özet tablolarda görüldü; G1a bu yüzden doğrulayıcı değil betimseldir ve öyle raporlanır.
**G1b — kapı (küçük GPU koşusu):** test skorları değişmez (referans/banka = 50 kapı normali, mevcut koşuyla aynı). Kalibrasyon = 30 HR normali (l_idx), 50'lik referansa karşı LOO'suz puanlanır → gerçek ayrık split-conformal, N_kal = 30, sıra ⌈31·0.9⌉ = 28, beklenen FAR 1 − 28/31 = %9.68 (toothbrush: N_kal = 10, sıra 10, beklenen %9.09). z-skorlar bu 30 kalibrasyon skorundan. Veri: MVTec, VisA, KSDD2 temiz, 20 seed (KSDD2: mevcut seed sayısı).
**Ölçüt (her iki parça, her veri seti):** FAR_LOO − FAR_ayrık farkı, her (kategori, seed) için kendi beklenen değerinden sapma olarak hesaplanır: e = FAR − E[FAR]. Fark Δe = e_LOO − e_ayrık, kategori-kümeli bootstrap (2000) %95 GA. **Eşdeğerlik payı ±2 pp** (Beta(5,46) SD'sinin yaklaşık yarısı). GA tamamen [−2, +2] içindeyse "LOO etkisi pratikte ihmal edilebilir"; GA payı aşarsa LOO etkisi raporlanır ve ana tablolar ayrık sürümle verilir. Beklenen yön (önceden beyan): LOO kalibrasyon skorlarını hafifçe büyütür → LOO daha tutucu (Δe ≤ 0).
**Uyarı:** G1b'de N_kal 50 yerine 30 olduğu için ayrık sürümün aralığı daha geniştir; bu kıyas LOO'nun yanlılığını ölçer, aynı N'de varyans kıyası değildir.

## 6f. W11 — Etiketsiz saha örneğinde kusur bulaşması (ÖN KAYIT, commit fe2183d, 29 Kasım 18:31:56; ilk çalıştırma 18:33)
**Soru (yazar, 29 Kasım; hakem B-5'te de vardı):** Saha düzeltme kuralları (R1, R2, R3, kural S) V'deki M görüntünün doğrulanmış normal olduğunu varsayar. V etiketsiz üretim akışından alınırsa içine kusurlu ürün karışır. Bunun FAR, recall ve S'nin yeniden-referans alarmı üzerindeki etkisi nedir?
**Veri:** E24 temiz hücreleri (VisA, MVTec, KSDD2; kapı, AnomalyDINO `all`, DINOv3-HR). E24 ile aynı yükleyici ve eşik kuralları (`analyze_transfer_bias_e24.thresholds`, `analyze_e24_selection_rule.decide`, δ_max = 1.0).
**Simülasyon:** her hücre, M ∈ {10, 20}, π ∈ {%0, 1, 2, 5, 10}, 20 bölme: k ~ Binom(M, π) kusurlu görüntü hücrenin kusurlu test görüntülerinden, M − k normal test normallerinden çekilir; V = bu M görüntü; FAR kalan normallerde, recall kalan kusurlarda. Aynı bölmede normal çekilişi ve rastgele sayılar tüm π'ler için ortaktır (eşli karşılaştırma; k, π ile monoton).
**Çıktılar:** her kural için ΔFAR = FAR(π) − FAR(0), Δrecall = recall(π) − recall(0); S için alarm oranı. Hücre → kategori → genel ortalama; %95 GA kategori-kümeli bootstrap (KSDD2: seed), 2000 tekrar.
**Önceden yazılan betimsel ölçüt:** her (veri seti, dedektör, kural, M) için π* = ızgaradaki en büyük π öyle ki her π' ≤ π için ΔFAR GA'sı [−2, +2] pp içinde **ve** Δrecall GA alt sınırı ≥ −2 pp. Genel geçti/kaldı yok; π* tabloları olduğu gibi raporlanır.
**Önceden beyan edilen beklenti:** kusurlu görüntülerin skoru yüksek → eşik yukarı kayar → FAR düşer (yanlış alarm açısından güvenli), recall düşer. R1 (medyan) bulaşmaya R2/R3'ten (90. yüzdelik) daha dayanıklı olmalı. Bulaşma S'nin yeniden-referans alarmını gereksiz yere tetikleyebilir.
**Pratik yorum için:** π* ≥ %5 çıkan kurallar "etiketsiz akıştan alınabilir", π* = %0 çıkanlar "uzman onayı gerekir" diye raporlanacak.

## 6g. Öngörü–doğrulama tutarlılığı, PatchCore (ÖN KAYIT, commit ecf1511, 30 Kasım ~13:37; PatchCore VisA/KSDD2 skorları henüz üretilmemişti)
**Bağlam:** W5 bölüm 4 (betimsel, ön kayıtsız): aktarım sapması yokken "test setinde ölçülen FAR'ı %15'i aşan kurulumların payı" Beta(N+1−k, k) + test setinin binom gürültüsü (beta-binom) ile öngörülüyor; VisA'da dört dedektörde öngörü ile gözlem arasındaki fark 0.4–3.3 pp. Bu, ön kayıtlı bir testle henüz görülmemiş bir dedektörde sınanır.
**Test:** PatchCore (G3), VisA, temiz, 20 seed, R0 (düzeltmesiz conformal eşik, N = 50). D = gözlenen pay − öngörülen pay. %95 GA kategori-kümeli bootstrap (2000).
**Birincil ölçüt (VisA):** |D| ≤ 5 pp → "öngörü, görülmemiş bir dedektörde de tutuyor". **İkincil (VisA):** D'nin GA'sı 0'ı içerir. KSDD2: yalnız betimsel (20 kurulum).
**Kapsam dışı:** MVTec — PatchCore MVTec ara sonuçları (62 hücre) bu ön kayıttan önce görüldü.
**Script:** `scripts/analyze_g3_consistency.py` (bu kayıtla birlikte yazıldı; commit'ten ve PatchCore VisA koşusu bitmeden çalıştırılmaz).

## 6h. W4 — Saha kurallarımız ile bilinen yöntemlerin karşılaştırması (ÖN KAYIT, commit 389c81e, 30 Kasım ~17:12; script bu commit'ten sonra ilk kez çalıştırılır)
**Soru (hakem B-1, B-5):** Önerdiğimiz saha kuralları (R1, R2, S) literatürdeki yöntemlerden daha mı iyi, eşit mi, daha mı kötü?
**Simülasyon:** E24 ile birebir aynı (hücre × 20 bölme; N = 50, q = 0.9, hedef %9.80; M doğrulanmış saha normali V; FAR kalan normallerde, recall tüm kusurlarda). Senaryolar: temiz VisA / MVTec / KSDD2 (M = 10, 20) ve gerçek kayma olarak MVTec AD 2 (normal ışıkta kalibrasyon, shift_1–3 / overexposed / underexposed koşullarında saha; M = 4, 6, 9). Dedektörler: kapı (LOO, E24'teki gibi), DINOv3-HR, AnomalyDINO, PaDiM, PatchCore (G3 yalnız skor olan yerde).
**Yöntemler:**
- Bizim: R0, R1, R2, S (δ_max = 1.0).
- **PAC (Deng 2026):** kalibrasyon skorlarında tolerans eşiği, α = 0.10, δ = 0.05 (Deng'in ana ayarı); N = 50 için sıra 49 (Deng'in N = 150 → 142 değeri script testinde birebir üretildi). Saha verisi kullanmaz.
- **WCP (Tibshirani ve ark. 2019), skor tabanlı:** yoğunluk oranı w(s) = P_saha(s)/P_lab(s), V'ye karşı kalibrasyon skorları üzerinde 1-boyutlu lojistik regresyonla (ridge 1.0) tahmin edilir; eşik = ağırlıklı q-kantil, w_test = median w(V) (sabit eşik yaklaşımı; makalede beyan edilir).
- **ACI (Gibbs & Candès 2021), ayrı senaryo:** etiketli geri bildirim gerektirdiği için "alarm verilen her ürünü operatör kontrol eder" varsayımıyla akış: normaller tek tek gelir, α_{t+1} = α_t + γ(0.10 − err_t), γ = 0.005. Yalnız ≥ 100 normallik akışlarda raporlanır (KSDD2; uygun VisA hücreleri). Kısa akış nedeniyle ACI'nin dezavantajlı olduğu önceden beyan edilir.
**Çıktılar:** her (senaryo, veri seti, dedektör, M, yöntem) için ortalama FAR, %9.80'e göre RMSE, FAR > %15 olan kurulum payı, recall.
**Birincil karar kuralı (önceden yazıldı):** RMSE(WCP) − RMSE(S) farkının kümeli bootstrap %95 GA'sı (kategori; KSDD2'de seed; 2000 tekrar). Kombinasyonların ≥ %50'sinde GA tamamen < 0 ise "ağırlıklı conformal S'den üstün"; ≥ %50'sinde tamamen > 0 ise "S üstün"; aksi halde "karşılaştırılabilir". PAC ve ACI: betimsel (FAR, %15'i aşma payı, R0'a göre recall maliyeti), geçti/kaldı yok.
**Önceden beyan edilen beklentiler:** PAC daha düşük FAR ve daha düşük recall verir (tutucu); sapma yokken WCP ≈ R2; az saha örneğinde (M = 4–10) WCP'nin yoğunluk oranı tahmini gürültülü olacağı için S'den kötü olabilir (Hennhöfer & Preisach 2026'nın düşük veri bulgusu).
**Sonuç ne çıkarsa çıksın raporlanır.** WCP üstün çıkarsa makalenin önerisi "S yerine WCP" olarak güncellenir; katkı "ölçüm çerçevesi" olduğu için bu çerçeveyi geçersiz kılmaz.
**Script:** `scripts/analyze_w4_baselines.py` (yöntem fonksiyonları yalnız sentetik veriyle birim testinden geçti; proje skorlarıyla çalıştırılmadı).

## 6i. W8 — İzleme kuralı: ARL0/ARL1, çift yönlü sınır, Faz I/II (ÖN KAYIT, commit 59e9a13, 30 Kasım ~17:20; script bu commit'ten sonra ilk kez çalıştırılır)
**Soru (hakem B-8):** E22'nin izleme kuralı (pencerede işaretli sayı > UCL → yeniden kalibre) yarımdı: ARL raporlanmadı, kural tek yönlüydü (FAR düşüren kaymayı görmüyor), limitler yalnız kalibrasyondan geliyordu (laboratuvar içi aktarım sapması yanlış alarmı artırıyordu).
**Akış modeli (E22 ile aynı, yarı-analitik):** etiketsiz üretim akışında gözlenebilen şey işaretleme oranı. Her hücre ve koşul için görüntü başına işaretleme olasılığı f_c = π·recall_c + (1−π)·FAR_c; FAR ve recall temiz kalibrasyon eşiğiyle koşulun test görüntülerinde ölçülür. Kontrol altı = temiz (G2 veri setleri) / regular (MVTec AD 2). W görüntülük pencere, alarm olasılığı kesin (binom), ARL (görüntü) = W / p.
**Tasarımlar:** D0 = yalnız kalibrasyondan, tek yönlü (E22); D1 = yalnız kalibrasyondan, çift yönlü (δ/2 + δ/2); **D2 = Faz I/II, çift yönlü:** kurulumdan sonra akışın ilk n1 görüntüsünde işaretli sayı x sayılır (etiket gerekmez; 200 benzetim), Faz II limitleri öngörü beta-binomundan BetaBin(W, x+½, n1−x+½) (Jeffreys) — Faz I tahmin belirsizliği dahil (Jensen ve ark. 2006).
**Birincil ayarlar:** W = 50, pencere başına δ = 0.01 (nominal ARL0 = 5000 görüntü), π = π0 = 0, n1 = 500. İkincil: W = 100; π = 0.02; n1 = 200.
**Koşullar:** G2 (VisA, KSDD2, MVTec; 9 bozma) ve MVTec AD 2 (overexposed, underexposed, shift_1–4); kapı (LOO), DINOv3-HR, AnomalyDINO.
**Ön kayıtlı ölçütler (birincil ayar):**
- **C1 (kontrol altı):** D2'nin koşullu ARL0 medyanı VisA, KSDD2, MVTec ve MVTec AD 2'nin her birinde ≥ 0.8 × nominal.
- **C2 (duyarlılık):** ortalama işaretleme oranı değişimi |Δf| ≥ 5 pp olan (veri seti, dedektör, koşul) gruplarının ≥ %75'inde D2'nin medyan ARL1'i ≤ D0'ınki.
- **C3 (kör nokta):** işaretleme oranı ≥ 2 pp DÜŞEN grupların ≥ %50'sinde D2 10 pencere içinde ≥ %50 olasılıkla alarm verir (5'ten az grup varsa betimsel).
Ek olarak: koşullu ARL0'ı nominalin yarısının altında kalan kurulum payı (D0, D1, D2).
**Önceden beyan edilen beklentiler:** D0, MVTec'te laboratuvar içi aktarım sapması nedeniyle nominalden kısa ARL0 verir; D2 bunu Faz I ile giderir. W = 50 ve δ = 0.01'de alt limit çoğunlukla etkisizdir (f = 0.1'de P(K = 0) ≈ %0.5 ≈ δ/2) → **C3'ün birincil ayarda başarısız olması beklenir**; alt limitin işlemesi için daha büyük W gerekir (W = 100 ikincil satırda raporlanır).
**Doğrulama:** script'in limit hesabı E22'nin UCL değerlerini birebir üretti (W = 50: δ = 0.05 → 10, δ = 0.01 → 13; W = 100, δ = 0.05 → 19; π0 = 0.05 → 13); proje skorlarıyla çalıştırılmadı.
**Script:** `scripts/analyze_w8_monitoring.py`.

## 6j. B1 — MVTec AD 2'de eşleşmiş %10 FAR'da recall: kayma mı, FAR şişmesi mi? (POST-HOC, BETİMSEL; ÖN KAYIT 2 Aralık 2026, script `scripts/run_b1_matched_far_control.py` bu commit'ten sonra ilk kez çalıştırılır)
**Neden:** Makale, güçlü ışık kaymasında Φ altındaki 20–57 pp recall kaybını "ayrışma bozuldu, recall tavanı" diye yorumluyor. Bu kayıp, FAR'ı %33–87 olan R0'a göre ölçülüyor. Exp A'daki oracle recall (%22.7–24.5) yalnız yeniden kalibrasyon alt kümesinde ve normal ışık karşılaştırması olmadan raporlandı; tüm hücrelerde ise eşleşmiş %10 FAR'da recall kaymada normal ışıktan düşük görünmüyor. Doğru cümleyi yazmak için aynı hücrelerde normal ışık değeri gerekiyor.
**Tanım (Exp A ile aynı):** her hücrede, koşulun normal skorlarının 90. yüzdeliği eşik; recall = o koşulun kusurlu skorlarından eşiği aşanların payı. AUROC da raporlanır.
**Alt kümeler:** (i) "M4"/"M6": yeniden kalibrasyon analizlerine giren hücreler (kaymış normal − M ≥ 5 ve kaymış kusur var), normal ışık normal/kusuru da olanlarla sınırlı; (ii) "all": hem normal ışık hem kayma verisi olan bütün hücreler. Dedektörler: Hybrid Gate (LOO), DINOv3-HR, AnomalyDINO. Koşullar: overexposed, underexposed, shift_1–3.
**İstatistik:** fark = kayma − normal ışık, hücre içinde eşli; hücre ortalaması; %95 GA kategori kümeli bootstrap (2000, seed 7).
**Önceden yazılan yorum kuralı (geçti/kaldı yok):** GA tamamen < 0 → "eşleşmiş FAR'da kayma recall'u bu alt kümede düşürüyor"; GA 0'ı içeriyor → "eşleşmiş FAR'da saptanabilir düşüş yok; Φ altındaki kayıp R0'ın FAR şişmesinden"; GA tamamen > 0 → "eşleşmiş FAR'da recall kaymada daha yüksek". Makalede post-hoc olarak etiketlenir; sonuç hangi yönde çıkarsa çıksın raporlanır.

## 6k. Kirlenme, sabit k kusurlu öğe (POST-HOC W11 TAKİBİ; ÖN KAYIT 2 Aralık 2026, script `scripts/run_k_contamination.py` bu commit'ten sonra ilk kez çalıştırılır)
**Neden:** Bağımsız hakem incelemesi (M5): W11'de V'deki kusurlu sayısı Binom(M, π); M = 10, π = %5'te çekimlerin ~%60'ında hiç kusur yok. Dolayısıyla "π* = %5" temiz ve kirli kurulumları karıştırıyor. Burada kusurlu sayısı sabit.
**Tasarım (W11 ile aynı hücreler, yükleyiciler, eşikler ve seçici):** VisA, MVTec AD, KSDD2; Hybrid Gate (LOO), AnomalyDINO, DINOv3-HR; M ∈ {10, 20}; k ∈ {0, 1, 2, 3}; kurallar R1, R2, R3, S; hücre başına 20 bölme. Her bölmede bir normal ve bir kusur permütasyonu tüm k'lerce paylaşılır (eşli): V = ilk (M − k) normal + ilk k kusur; E = kalan normaller (FAR); D = kalan kusurlar (recall). Uygunluk: (normal − M) ≥ 5 ve kusur ≥ 6.
**Çıktılar:** (a) ortalama ΔFAR(k), ΔRecall(k) (k = 0'a göre, bölme içinde eşli); hücre → birim (kategori; KSDD2'de seed) → birimler ortalaması; %95 GA birim-kümeli bootstrap (2000). Betimsel tolerans (W11 ile aynı marj): ΔFAR GA'sı [−2, +2] pp içinde ve ΔRecall GA alt sınırı ≥ −2 pp ise "k tolere ediliyor". (b) Kurulum düzeyinde risk: eşli k = 0'a göre recall kaybı > 5 pp olan kurulumların payı; FAR > %15 olan kurulumların payı (k'de ve k = 0'da).
**Geçti/kaldı ölçütü yok.** Sonuç ne çıkarsa çıksın raporlanır; makalede kirlenme iddiası bu tablolara göre "M_rec saha örneğinde k kusurlu öğe" diliyle yeniden yazılır.

## 6l. İstasyon kabul kuralı (JCGM 106 tarzı) — ÖN KAYIT 2 Aralık 2026; `scripts/run_acceptance_rule.py --part B` bu commit'ten sonra ilk kez çalıştırılır
**Neden:** Makaledeki guard band yalnızca bir analoji. Doğrulama ölçümüne (K alarm / M doğrulanmış normal) gerçek bir kabul sınırı ve risk hesabı eklenir.
**Model:** Ölçülen büyüklük Y = istasyon FAR'ı. Ön bilgi (exchangeable durumda) Y ~ Beta(a, b), (a, b) = (N + 1 − r, r), q = 0.90. Doğrulama: K | Y ~ Binom(M, Y). Posterior: Beta(a + K, b + M − K); istasyona özgü %95 aralık buradan. Spesifikasyon Y ≤ L = %15. Özgül tüketici riski R*(K) = P(Y > L | K). Kural: K ≤ K_A ise kabul; K_A = R*(K) ≤ δ = %5 olan en büyük K; kabul sınırı A_L = K_A / M, guard band w = L − A_L. Global riskler (JCGM 106 Bölüm 9): R_C = Σ_{K≤K_A} BB(K) R*(K), R_P = Σ_{K>K_A} BB(K)(1 − R*(K)).
**Kısım A (analitik, veri yok; commit'ten önce çalıştırıldı ve Monte Carlo ile doğrulandı):** N ∈ {30, 50, 100}, M ∈ {30, 50, 100, 150, 200, 400} için K_A, A_L, w, P(kabul), R_C, R_P.
**Kısım B (veri; bu commit'ten sonra):** Tablo III kurulumları (R0 eşiği; VisA, KSDD2, MVTec AD; Hybrid Gate disjoint, DINOv3-HR, AnomalyDINO, PaDiM, PatchCore). Her hücrede K = test normallerindeki alarm, M = test normali sayısı, (a, b) hücrenin kalibrasyon boyutundan. Gözlenen kabul oranı ile tahmin edilen oran (hücre ortalaması P_BB(K ≤ K_A)) karşılaştırılır; fark için %95 GA kategori-kümeli bootstrap (KSDD2: seed), 2000 tekrar. Ayrıca posterior %95 aralığının medyan genişliği.
**Önceden yazılan beklenti ve yorum (geçti/kaldı yok):** Exchangeable veri setlerinde (VisA, KSDD2) gözlenen ≈ tahmin; transfer bias olan MVTec AD'de gözlenen < tahmin (kural sapmayı reddetme olarak yakalar). Sonuç hangi yönde çıkarsa çıksın raporlanır.

## 6m. Stage 3–4 analizlerinin disjoint Hybrid Gate ile yeniden koşulması — ÖN KAYIT 2 Aralık 2026; `scripts/run_gate_dj_stage34.py` bu commit'ten sonra ilk kez çalıştırılır
**Neden:** Bağımsız hakem incelemesi: makalenin birincil Gate varyantı disjoint (N = 30, Tablo III), ama Stage 3–4 analizleri (G2 yeniden kalibrasyon, W4 karşılaştırmaları, W11 ve 6k kirlenme, W8 izleme) LOO Gate (N = 50) ile yapıldı. LOO kalibrasyon yalnızca yaklaşık değiştirilebilir; z-normalizasyon da kalibrasyon kümesinden.
**Tasarım (analiz kodu değişmez):** `run_gate_dj_stage34.py` mevcut analiz script'lerini (analyze_g2, analyze_w4_baselines, analyze_w11_contamination, run_k_contamination, analyze_w8_monitoring) içe aktarır ve yalnızca yüklenen veriyi değiştirir: VisA, KSDD2, MVTec AD'nin temiz ve pertürbe (re-reference olmayan) Gate skor dosyalarında s_vlm_cal / s_lr_cal yerine G1b'nin 30 disjoint kalibrasyon normali (aynı kategori ve seed). Test skorları değişmez (aynı 50 görüntülük referans bankası; pertürbe koşularda kalibrasyon temiz kalır — kontrol edildi). z-normalizasyon disjoint kalibrasyondan. Konformal hedef 3/31 = %9.68; W8'in laboratuvar-temelli sınırları N = 30 ile. Tohumlar, bölmeler, M ızgaraları, kurallar ve ölçütler orijinal ön kayıtlardaki gibi. Çıktılar `experiments/gate_dj_stage34/` altına; orijinal sonuç dosyalarına dokunulmaz.
**Kapsam dışı (disjoint kalibrasyon skoru yok, GPU ile yeniden skorlama gerekir, ertelendi):** MVTec AD 2 ve re-reference (_ref) koşuları. Bu hücrelerde Gate LOO kalır ve makalede böyle işaretlenir (G2 '|ref' Gate hücreleri bu koşuda karışık olduğundan raporlanmaz).
**Raporlama:** Makalede Gate için Stage 3–4 sayıları, mümkün olan yerlerde disjoint değerlerle değiştirilir; LOO değerleri Supplement'e taşınır. Orijinal ön kayıtların ölçütleri (G2 Q1–Q4, W4 RMSE kuralı, W11/6k tolerans, W8 C1–C3) Gate için disjoint verilerle yeniden değerlendirilir; Gate için sonucu değişen her ölçüt metinde belirtilir.
**Önceden yazılan beklenti (geçti/kaldı yok):** FAR tabanlı sayılar LOO'ya göre çoğunlukla ±2 pp içinde; MVTec AD'de disjoint Gate'in temiz FAR fazlası LOO'dan büyük (G1b denetimi: +3.95 pp'ye karşı +2.69 pp), bu yüzden orada transfer bias kaynaklı FAR sayılarının daha yüksek çıkması beklenir. N = 30 daha geniş Beta dağılımı verdiği için FAR > %15 payları ve W8'deki laboratuvar-temelli (D0/D1) kısa-ARL payları LOO'dan yüksek olabilir; D2 (Faz I) payının ~%1 civarında kalması beklenir. Kirlenme toleransında (R1, k = 1) hücre sayısı ±1–2 değişebilir. Sonuç hangi yönde çıkarsa çıksın raporlanır.

## 6n. Faz I p-chart temel çizgileri (S4c) ve seçici doğrulaması (W3) disjoint Hybrid Gate ile — ÖN KAYIT 2 Aralık 2026; `scripts/run_gate_dj_pchart.py` bu commit'ten sonra ilk kez çalıştırılır
**Neden:** 6m'nin kapsamı dışında kaldı: S4c'deki Faz I p-chart temel çizgileri (`run_extra_experiments.exp_b`) VisA, KSDD2 ve MVTec AD'de LOO Gate içeriyor. Makalenin özetindeki "3–8%" bu tablodan.
**Tasarım:** exp_b ile aynı hesap (W = 50, δ = 0.01, π = 0, n_I = 500, hücre başına R_PHASE1 Faz I çekimi; plug-in Binom, 3σ Shewhart ve D2 Beta-Binom sınır tabloları). Gate kalibrasyonu 6m'deki gibi G1b'den (`run_gate_dj_stage34.install()`). İki bildirilen fark: (i) D0/D1 laboratuvar sınırları dedektör başına kalibrasyon boyutundan (disjoint Gate N = 30, diğerleri N = 50); 6m'de W8 için yapılan düzeltmenin aynısı. (ii) Her dedektör alt kümesi kendi default_rng(42) akışını kullanır; bu yüzden LOO sütunu da aynı kodla yeniden hesaplanır (S4c'den kopyalanmaz). MVTec AD 2 değişmez (Gate orada LOO). Çıktı: `experiments/gate_dj_stage34/pchart_6n.json`.
**Kısım W3 (seçici doğrulaması, S1–S3):** Değişmemiş `analyze_e24_selection_rule.py`, 6m yükleyicisiyle çalıştırılır (Gate kalibrasyonu G1b'den, hedef %9.68, MVTec AD 2'de Gate yok). Yalnızca VisA, KSDD2 ve MVTec AD Gate tabloları kullanılır: orijinal W3 çıktısındaki LOO Gate tablolarının yerine konur; diğer tüm tablolar (diğer dedektörler; Gate'in LOO kaldığı MVTec AD 2) korunur ve S1–S3 değişmemiş formüllerle yeniden hesaplanır. Çıktı: `w3__e24_selection_rule_w3.json` (ham) ve `w3_combined_6n.json`.
**Kapsam dışı kalan, LOO Gate kullanan analizler:** W1 (bölünmüş yarılarla yayılım testi; Beta(5,46) tasarıma gömülü) ve W2 (eşit toplam N = 50 kontrolü; tasarım N = 50 kaynak normal gerektirir). Bunlar makalede LOO Gate ile yapılmış olarak işaretlenir.
**Önceden yazılan beklenti (geçti/kaldı yok):** W3'te S1–S3 kararları değişmez; Gate'in temiz veri alarm oranı ve recall maliyeti LOO'ya yakın kalır. p-chart: Plug-in, 3σ ve D2 sınırları N'ye bağlı değil; bu yöntemlerde pay değişimi yalnızca Gate'in temiz FAR'ındaki farktan gelir ve ±1 pp içinde kalır (3σ yaklaşık %7–8, plug-in %3, D2 ~%1). D0/D1, W8 düzeltmesindeki gibi değişir. LOO sütunu S4c'yi RNG akışı farkı dışında (±0.5 pp) yeniden üretmeli. Sonuç hangi yönde çıkarsa çıksın raporlanır.

## 6o. Dedektör AUROC tablosu (yayımlanmış değerlerle karşılaştırma) — ÖN KAYIT 2 Aralık 2026; `scripts/run_auroc_table.py` bu commit'ten sonra ilk kez çalıştırılır
**Neden:** Bağımsız hakem incelemesi: dedektör uygulamalarının yayımlanmış başarımı yeniden ürettiğine dair bir tablo isteniyor.
**Halihazırda var olan (daha önce koşulmuş ve görülmüş, yalnızca derlenecek):** AnomalyDINO resmi few-shot protokolü (`experiments/anomalydino_official/summary.json`; MVTec 1–16 shot 96.5/96.7/97.6/98.0/98.3, VisA 85.6/88.3/91.2/92.5/93.8; yayımlanan AnomalyDINO-S 448: MVTec 96.5/96.7/97.6/98.0/98.3, VisA 85.6/88.3/91.3/92.6/93.8, tam eğitim MVTec 99.3, VisA 97.2 — Damm vd., WACV 2025, Tablo 2–3 ve ek Tablo 5). anomalib 2.7.1 koşuları: PaDiM R18 MVTec N = 50 için 86.5, tam eğitim için 91.3 (anomalib README R18: 89.1); PatchCore WRN-50 MVTec N = 50 için 95.1, tam eğitim için 98.2 (anomalib README: 98.0; Roth vd. 2022, PatchCore-1%: 99.0).
**Yeni hesap (bu commit'ten sonra):** Makalenin kendi hücrelerinde (Tablo III ile aynı yükleyiciler) görüntü düzeyi AUROC: Hybrid Gate (disjoint), DINOv3-HR, AnomalyDINO, PaDiM, PatchCore; VisA, KSDD2, MVTec AD, MVTec AD 2 (yalnızca normal ışık). AUROC Mann–Whitney (bağlar 1/2); seed'ler kategori içinde, sonra kategoriler üzerinden ortalama; %95 GA kategori-kümeli bootstrap (KSDD2: seed), 2000 tekrar. Çıktı: `experiments/w5/auroc_table_6o.json`; Supplement Tablo S4e.
**Önceden yazılan beklenti (geçti/kaldı yok):** 80 normallik bankayla (g ∪ l) MVTec AD'de AnomalyDINO, 16-shot (98.3) ile tam eğitim (99.3) arasında; PatchCore, anomalib N = 50 (95.1) ile tam eğitim (98.2) arasında; PaDiM, N = 50 (86.5) ile tam eğitim (91.3) arasında. VisA'da AnomalyDINO 16-shot (93.8) ile tam eğitim (97.2) arasında. AUROC yalnızca test skorlarına dayanır; LOO kalibrasyon onu etkilemez. Beklenen aralığın dışına çıkan her değer gerekçesiyle raporlanır. DINOv3-HR, Hybrid Gate ve KSDD2/MVTec AD 2 için yayımlanmış karşılaştırma değeri yok; betimsel raporlanır. Sonuç hangi yönde çıkarsa çıksın raporlanır.

## 6p. Stage 4: eşleşik medyan ANOS0'da kart karşılaştırması — ÖN KAYIT 2 Aralık 2026; `scripts/run_matched_anos0.py` bu commit'ten sonra ilk kez çalıştırılır
**Neden:** Bağımsız hakem incelemesi: makale "p-chart'lar ANOS0-eşleşik değil" diyor. Soru: D2'nin daha düşük kısa-ARL payı yalnızca daha tutucu olmasından mı geliyor?
**Tasarım:** W = 50, n_I = 500, π = 0. Kartlar: D0 (laboratuvar; kalibrasyon Beta karışımından üst sınır; disjoint Gate N = 30, diğerleri N = 50), Faz I 3σ p-chart (çarpan k), Faz I kesin plug-in Binom (iki yönlü δ/2), D2 Beta-Binom öngörüsel (Jeffreys, iki yönlü δ/2). Her kartın tek parametresi veri seti başına ayarlanır: o veri setindeki tüm istasyonların medyan ANOS0'ı, sabit ızgarada 5.000 görüntüye eşit veya üstündeki en küçük değer olur (δ: [1e-5, 0.3]'te 120 log aralıklı; k: [1.5, 6]'da 161 değer). İstasyon = W8 hücresi (kategori, seed, dedektör) × 200 Faz I çekimi (veri seti başına default_rng(42)); tüm Faz I kartları aynı çekimleri kullanır (eşli). Veri: VisA, KSDD2, MVTec AD disjoint Gate ile (6m yükleyicisi); MVTec AD 2 makaledeki gibi (Gate LOO).
**Çıktılar:** Veri seti başına ayarlanan parametre, ulaşılan medyan ANOS0, ANOS0 < 2.500 olan istasyon payı. |ortalama Δf| ≥ 5 pp kayma gruplarında (W8 ile aynı) kart başına medyan ANOS1 ve D2'nin en az o kadar hızlı olduğu grupların payı. Çıktı: `experiments/gate_dj_stage34/matched_anos0_6p.json`.
**Makale metni:** Sonuç ne olursa olsun Stage 4'e şu eklenir: alarm oranı FAR'ın ve π·(recall)'ın karışımını izler; π küçükken recall kaybı alarm oranında görünmez, bunu yalnızca periyodik kusur denetimi gösterir. Gandy–Kvaløy (2013) bootstrap sınırları uygulanmaz; alternatif olarak atıflı kalır.
**Önceden yazılan beklenti (geçti/kaldı yok):** Asıl fayda Faz I tahmininden gelir: eşleşik ANOS0'da D0'ın kısa-ARL payı Faz I kartlarından belirgin biçimde yüksek kalır (istasyonlar arası FAR yayılımını kaldırmaz). n_I = 500'de D2 ile plug-in arasındaki fark küçülür (yaklaşık 1 pp içinde); 3σ, eğik dağılım nedeniyle bu ikisine yakın ya da biraz kötü olabilir. ANOS1'de Faz I kartları birbirine yakın, D0'dan hızlı olmalı. Sonuç hangi yönde çıkarsa çıksın raporlanır.
**6p-d1 yeniden üretim düzeltmesi (16 Aralık 2026):** 6p Faz I çekimlerini hücrelere sıralanmamış dosya sırasıyla dağıttığı için 2 Aralık sonuçları birebir yeniden üretilemiyor (bkz. 6q-d1). Betik hücreleri (kategori, seed, dedektör) sırasıyla işleyecek şekilde düzeltildi ve sonuç ayrı dosyaya yazılır (`matched_anos0_6p_sorted.json`); orijinal `matched_anos0_6p.json` arşivde aynen kalır. Tasarım, ızgaralar ve çıktı tanımları değişmez. Sıralı düzenin etkisi commit'ten önce bellekte denetlendi: tüm parametreler ve D0 birebir aynı, Faz I kısa-çalışma paylarında fark ≤ 0,35 pp. Ek Tablo S4f sıralı sonucu raporlar. Grup özeti (40 kayma grubu) sıralı koşuda şöyle değişti: medyan ANOS1 D2 146 → 151, plug-in 124,8 → 124,6 (D0 102 ve kσ 141 aynı); D2'nin D0 kadar hızlı olduğu grup payı %50 (aynı), kσ'ya karşı %35 → %40, plug-in'e karşı %50 → %55. Makale V-D bu sıralı değerleri kullanır. **Toothbrush notu (16 Aralık 2026, iç revizyon kontrolü):** 6p ve 6q, MVTec AD toothbrush'taki 20 Hybrid Gate hücresine D0 sınırı ve kabul sınırı için N = 30 atar; bu hücrelerde gerçek N_cal = 10. N = 10 ile yeniden hesaplandığında S4f ve S4g'deki tüm raporlanan değerler değişmedi (kabul sınırı her iki N için 16); yalnızca 6q(C)'de seçilen D0 parametresi değişti, medyan ve pay aynı kaldı. Betikler değiştirilmedi; durum Ek S4f/S4g dipnotlarında açıklanır.

## 6q. Stage 4: kabul edilmiş istasyonlarda izleme (kabul koşullu 6p) — ÖN KAYIT 16 Aralık 2026; `scripts/run_accepted_monitoring.py` bu commit'ten sonra veri üzerinde ilk kez çalıştırılır
**Neden:** İç inceleme (16 Aralık 2026, §2): 6p her başlangıç hücresini izlemeye alıyor, Aşama 2 kabul koşulunu (K ≤ K_A, 6l) uygulamıyor; makale ise Stage 4'ü "post-verification" izleme olarak sunuyor (özet, Şekil 1 ve 6, VI-A). Soru: Faz I tahmininin kısa-çalışma payını düşürme etkisi yalnızca kabul edilmiş istasyonlarda da sürüyor mu? Kapsam dondurma kararının (v2.4) yazar onaylı istisnasıdır (16 Aralık 2026).
**Sabit tutulanlar (6p ile birebir; fonksiyonlar `run_matched_anos0.py`'den içe aktarılır):** W = 50, n_I = 500, π = 0; kartlar D0, Faz I kσ p-chart, Faz I kesin plug-in Binom, D2 Beta-Binom; ızgaralar; veri ve yükleyiciler (VisA, KSDD2, MVTec AD disjoint Gate N = 30; MVTec AD 2 Gate LOO); istasyon başına 200 eşli Faz I çekimi (veri seti başına default_rng(42)); kısa çalışma ölçütü ANOS0 < 2.500; eşik R0 sabit.
**Kabul (yeni):** Her istasyon için Faz I ve Faz II'den bağımsız M_ver = 150 normallik doğrulama örneği varsayılır. Kural 6l (`run_acceptance_rule.rule`): L = %15, δ_A = 0,05, önsel Beta(N + 1 − r, r), q = 0,90; N istasyonun kalibrasyon boyutu (6p'deki gibi). Kabul olasılığı analitik: w_i = P[Binom(150, f_i) ≤ K_A(N_i, 150)]. Her istasyon × Faz I çekimine w_i / 200 ağırlığı verilir. Ağırlıklı medyan: birikimli ağırlığı ≥ 1/2 olan en küçük değer.
**Analizler:**
- **(A) Birincil:** f_i = 6p'deki ölçülmüş temiz FAR. Her kart kabul ağırlıklı popülasyonda yeniden ayarlanır (ağırlıklı medyan ANOS0 ≥ 5.000 olan en küçük ızgara değeri). Çıktı: parametre, ağırlıklı medyan, ağırlıklı kısa-çalışma payı, beklenen kabul oranı.
- **(B) İkincil:** 6p parametreleri değiştirilmeden ağırlıklı kısa-çalışma payı. Bu hesap iç incelemede zaten yapıldığı için ön kayıtlı değildir; yalnızca karşılaştırma için raporlanır.
- **(C) Duyarlılık (FAR belirsizliği):** Her hücrede k_i (test normallerindeki alarm) ve n_i (test normali sayısı) skor dosyalarından alınır. Her hücre için 200 gerçekleşme: f* ~ Beta(k_i + 0,5, n_i − k_i + 0,5) ve bundan bağımsız bir Faz I çekimi x ~ Binom(500, f*) (veri seti başına default_rng(43)). Kabul ağırlığı f*'tan yeniden hesaplanır; (A) bu birleşik gerçekleşmeler üzerinde tekrarlanır.
- **Kayma grupları:** 6p'deki gibi |ort. Δf| ≥ 5 pp grupları; (A) parametreleriyle hücre başına Faz I çekimleri üzerinden medyan ANOS1, sonra hücreler üzerinde kabul ağırlıklı medyan; D2'nin en az o kadar hızlı olduğu grupların payı.
**Öz-kontrol:** Yeni çıktı üretmeden önce, ağırlıksız durumda 6p'nin kendi ayar fonksiyonuyla `matched_anos0_6p.json` parametreleri ve medyanları birebir yeniden üretilir; tutmazsa çalıştırma durur. Sentetik veriyle birim testi (`--selftest`) commit'ten önce çalıştırıldı (veri dosyası okunmadı).
**Önceden sabitlenen karar kuralı (makale metni):**
- **K1:** (A)'da D0 kısa-çalışma payı − D2 kısa-çalışma payı her dört veri setinde ≥ 5 pp ise "Faz I tahmini kısa-çalışma payını düşürür" iddiası kabul edilmiş istasyonlar için korunur; özet, Şekil 6 ve Şekil 1 (A) sayılarıyla güncellenir.
- **K2:** Aksi halde iddia özet ve VI-A'da "kabul koşulu uygulanmamış tüm başlangıç hücreleri" ile sınırlanır; kabul sonrası sonuç ayrı cümleyle ve ek tabloda raporlanır; Şekil 1'deki "Short-run share: 8–11%" kaldırılır ya da koşullu yazılır.
- (C), (A) ile aynı K1/K2 sınıflamasını vermezse sonuç "FAR tahmin belirsizliğine duyarlı" diye raporlanır ve K1 kullanılmaz.
- 5 pp eşiği yazar onaylıdır (16 Aralık 2026); bir standarttan gelmez.
**Önceden yazılan beklenti (geçti/kaldı yok):** Kabul yüksek FAR'lı hücreleri ayıklar ve D0'ın payını belirgin düşürür; yeniden ayardan sonra D0–D2 farkı daralır; MVTec AD 2'de fark sıfıra yaklaşabilir ya da tersine dönebilir. Sonuç hangi yönde çıkarsa çıksın raporlanır.
**Kapsam dışı:** Kabulden sonra eşik değişimi (R1, R2, Φ) ve yeniden doğrulama; makalede sınırlılık olarak yazılır.
**Çıktı:** `experiments/gate_dj_stage34/accepted_monitoring_6q.json`.
**6q-d1 düzeltmesi (16 Aralık 2026, ikinci çalıştırmadan önce):** İlk veri çalıştırması (16 Aralık 11:45, Windows, `anomaly` ortamı) MVTec AD'de öz-kontrolde durdu; çıktı dosyası yazılmadı. Durmadan önce VisA ve KSDD2 için (A), (B), (C) kısa-çalışma payları ekrana yazıldı ve görüldü (D0 − D2 farkı (A)'da ~27,6 ve ~15,7 pp; (C)'de ~25,7 ve ~16,1 pp). Neden: 6p, Faz I çekimlerini hücrelere dizin okuma sırasıyla (sıralanmamış glob) dağıtıyor; 2 Aralık'taki sıra geri getirilemiyor. Kod (commit 8836f5d ile bayt bayt aynı), veri (KSDD2 FAR ve kayma grubu ortalamaları 6p ile aynı) ve numpy sürümü (1.26–2.5 aynı çekimler) elendi; yalnızca sıra değiştirildiğinde KSDD2 D2 kısa-çalışma payı %7,6–8,4 arasında oynuyor. Değişiklikler: (1) hücreler sabit sırada, (kategori, seed, dedektör) anahtarına göre sıralanarak işlenir. (2) Öz-kontrol: D0 sıradan bağımsız olduğu için 6p ile birebir (parametre, medyan, kısa-çalışma payı); Faz I kartlarında ayarlanan parametre 6p ile aynı olmalı, medyan ve pay 6p'nin yanında raporlanır, geçti/kaldı toleransı yoktur. Bu öz-kontrolün sıralı düzende geçtiği commit'ten önce bellekte (dosya yazmadan) denetlendi: dört veri setinde tüm parametreler 6p ile aynı, Faz I paylarında fark ≤ 0,35 pp. Karar kuralı (K1/K2), 5 pp eşiği, kartlar, ızgaralar, kabul kuralı ve (A)/(B)/(C) analizleri değişmez. 6q dört veri setinde baştan bir kez çalıştırılır. Not: 6p'nin makaledeki payları da bu sıra kaynaklı ~±1 pp Monte Carlo değişkenliği taşır; 3. adımda ele alınacak.

## 6r. Stage 4: düşük FAR hedefinde (q = 0,99) kabul koşullu izleme, sentetik istasyonlar — KAYIT 18 Aralık 2026; `scripts/run_low_far_monitoring.py` bu commit'ten sonra ilk kez çalıştırılır
**Neden:** Dış hakem tarzı yorum (18 Aralık 2026, madde 3): ana deneyler q = 0,90 (nominal FAR %10); gerçek AOI hedefleri ≤ %1. Aşama 2 q = 0,99'da analitik olarak var (Ek S1g), Aşama 4 yok. Soru: Faz I tahmininin kısa-çalışma payını düşürme etkisi (6q, K1) q = 0,99'a taşınıyor mu? Kapsam dondurmasının yazar onaylı istisnası (18 Aralık 2026). Makalede "registered before running" olarak etiketlenir.
**Veri:** Benchmark verisi kullanılmaz. İstasyon FAR'ı değiştirilebilir durumdaki kalibrasyon yasasından çekilir: f ~ Beta(N + 1 − r, r), r = ⌈(N + 1)q⌉, q = 0,99, N_cal ∈ {100, 300} (Δ = 0, birincil). İkincil: ortalaması Δ = +0,5 pp kaydırılmış, yoğunluğu (N + 1) aynı Beta. (N, Δ) başına 4.000 istasyon, istasyon başına 200 Faz I çekimi x ~ Binom(n_I, f); her (N, Δ, tasarım) hücresi için default_rng(61).
**Kabul (6l kuralı, q = 0,99, Ek S1g ile aynı):** L = %2, δ_A = 0,05; M_ver = 400 (N = 100) ve 1.000 (N = 300). Ağırlık w = P[Binom(M_ver, f) ≤ K_A]; her istasyon × Faz I çekimine w/200.
**Kartlar (6p/6q tanımları):** D0 (kalibrasyon karışımından laboratuvar sınırı, (N, q = 0,99)), Faz I kσ p-chart, Faz I kesin plug-in Binom, D2 Beta-Binom (Jeffreys).
**Tasarımlar:** birincil W = 200, n_I = 2.000 (pencere başına ~2 beklenen alarm); ikincil W = 50, n_I = 500 (q = 0,90 tasarımı aynen).
**Ayar ve çıktılar:** Her (N, Δ, tasarım) için her kartın tek parametresi, ağırlıklı medyan ANOS0 ≥ 5.000 görüntü olan en küçük ızgara değerine ayarlanır (ızgaralar 6p ile aynı). Çıktılar: parametre, ağırlıklı medyan ANOS0, ağırlıklı kısa-çalışma payı (ANOS0 < 2.500), beklenen kabul oranı; kayma: her istasyonun FAR'ı iki katına çıkarılır (f → 2f), istasyon başına medyan ANOS1'in ağırlıklı medyanı. Izgarada hedefe ulaşan değer yoksa bu raporlanır.
**Önceden sabitlenen karar kuralı:**
- **K1:** Birincil tasarımda, Δ = 0 için, D0 kısa-çalışma payı − D2 kısa-çalışma payı her iki N_cal değerinde ≥ 5 pp ise makale, Faz I tahmininin etkisinin q = 0,99'da da sürdüğünü yazar (bir cümle, Ek tablo).
- **K2:** Aksi halde makale bulguyu q = 0,90 ile sınırlar ve q = 0,99 sonucunu ayrı cümleyle raporlar.
- İkincil tasarım ve Δ = +0,5 pp betimseldir; geçti/kaldı yoktur. 5 pp eşiği 6q ile aynıdır (yazar onaylı).
**Öz-kontrol:** Çıktıdan önce q = 0,90, N = 50, W = 50'de bu betiğin D0 sınırları 6p'nin (`run_matched_anos0.table`) sınırlarıyla tüm ızgarada aynı olmalı; değilse çalıştırma durur.
**Kayıttan önce görülenler (açıklama):** Betiğin `--selftest` çalıştırması (N = 100, Δ = 0, yalnızca ikincil tasarım, 200 istasyon × 20 Faz I çekimi) kayıttan önce yapıldı ve çıktısı görüldü: ağırlıklı kısa-çalışma payı D0 %9,9 (medyan ANOS0 ~47.000; tamsayı sınırı nedeniyle hedefe yaklaşamıyor), kσ %35,7, plug-in %35,8, D2 %17,6. Birincil tasarım ve N = 300 çalıştırılmadı.
**Önceden yazılan beklenti (geçti/kaldı yok):** %1 FAR'da D0'ın tamsayı sınırı ayarı daha da kabalaştırır; D0 hedefin çok üstünde kalıp az kısa çalışma üretebilir; bu durumda karar K2 olabilir. Sonuç hangi yönde çıkarsa çıksın raporlanır.
**Çıktı:** `experiments/gate_dj_stage34/low_far_6r.json`.

## 7. Maliyet modeli 🔶
E[t(x)] = t_read + t_gate + f(π)·t_stage2, f(π) = π·recall + (1 − π)·FAR.
- Bileşen süreleri ölçülür ✅; benchmark akışında duvar saati ile toplanabilirlik ±%1–3 ✅.
- **Bağımsız doğrulama:** farklı π akışlarında duvar saati (E17) ☐.
- Başabaş: kapı kazançlıdır ⇔ t_gate < (1 − f(π))·t_stage2.

## 8. Doğrulama matrisi
| Adım | Doğrulama | Deney | Durum |
|---|---|---|---|
| §3 Type B | Analitik ↔ 20 seed deneysel FAR | E1/F2 | ✅ |
| §3 Tasarım formülleri | N taraması (alt örnekleme) | E21 | ✅ (VisA birebir; MVTec/KSDD2 aktarım sapması) |
| §3 Üst sınırlı eşik / conformal | Kapsama (P(FAR > p_max)), ortalama FAR | E21 | ✅ |
| §4 Dedektörden bağımsızlık | İki Aşama 2 ile aynı kapı | E15b | ✅ MVTec/VisA/KSDD2 (MVTec AD 2 sürüyor) |
| §5 Karar kuralı | Recall/FAR tabloları | E18 | 🔶 |
| §6 İzleme | Kayma tespit gecikmesi / yanlış alarm | E22 | 🔶 temel kural ✅ (§2.18); Faz I/II ve çift yönlü kural ☐ |
| §6b Aktarım sapması | Doğrulama kümesiyle düzeltme (M taraması) | E24 | 🔶 Adım 1–2 ✅ |
| §7 Maliyet modeli | π-akışlarında duvar saati | E17 | ☐ |

## 9. Değişiklik kaydı
- **v0.1 (25 Kasım):** İlk taslak. Type B formülü yeniden türetildi ve sayısal olarak doğrulandı (N = 50, q = 0.9 → %11.57). İzleme kuralı (§6) ve tasarım formülleri (§3) tanımlandı; doğrulamaları E21/E22.
- **v0.2 (26 Kasım):** E21 sonuçları işlendi: binom bileşeni, aktarım sapması, conformal ve PAC eşikleri doğrulandı; birincil eşik için conformal sırası karar noktası olarak işaretlendi.
- **v0.3 (26 Kasım):** Birincil eşik kuralı split-conformal sırası olarak sabitlendi (yazar kararı); doğrusal kantil karşılaştırma kuralı.
- **v0.4 (26 Kasım):** Birincil sıralama füzyonsuz (§5; yazar kararı, plan §2.16–2.17). Kapı ablasyonu: VLM kapı skorunun bileşeni olarak MVTec/VisA'da anlamlı katkı yapıyor.
- **v0.5 (27 Kasım):** §6b eklendi — aktarım sapmasının tanımlanması ve sahadan M normalle düzeltilmesi (E24) tasarımı; ölçütler sonuç görülmeden sabitlendi.
- **v0.6 (27 Kasım 23:20):** W1 (döngüsel olmayan bütçe testi, kabul ölçütüyle) ve W2 (eşit N kontrolü) tasarımı, sonuçlardan önce.
- **Ön kayıt zaman damgası:** v0.5–v0.6 (E24 tasarımı ve W1/W2 ölçütleri) commit `7ba78ef95b7500a1077d80d2e96d619a7d002660` ile kayıt altına alındı (27 Kasım 2026). Not: E24 Adım 1–3 ve W1/W2 sonuçları bu commit'ten önce hesaplanmıştı; commit ölçütlerin değiştirilmediğini belgeler, sonuçlardan önce yazıldıklarını değil (bu, metin dosyalarının daha önceki sürümleriyle ve günlükteki saatlerle desteklenir). Bundan sonraki ön kayıtlar (W3 vb.) sonuçlardan ÖNCE commit edilecek.
- **v0.7 (28 Kasım 03:10):** W3 seçim kuralı S ve başarı ölçütleri S1–S3 ön kayıt (kod yazıldı, çalıştırılmadı; commit sonrası çalıştırılacak).
- **W3 ön kayıt zaman damgası:** commit `4585ba8d94aeaa840947aeeee8fa7653a5710610` (28 Kasım 2026, ~02:54). `analyze_e24_selection_rule.py` bu commit'ten SONRA ilk kez çalıştırıldı.
- **v0.8 (28 Kasım 09:00):** §6c G2 yapay kayma deneyi tasarımı (yazar onayı bekliyor).
- **v0.9 (28 Kasım 09:40):** G2 aile altyapısı yazıldı (deney ailesi: bağımsız işler, ara sonuç, durdur/sürdür — yazar isteği).
- **v1.0 (28 Kasım 09:20):** G2 analiz ön kaydı (Q1–Q4 ölçütleri); `analyze_g2.py` yazıldı, çalıştırılmadı.
- **G2 analiz ön kaydı zaman damgası:** commit `67e2f8bb137482df39960dc6ddb2edded730b3e4` (28 Kasım 2026, ~09:10). `analyze_g2.py` bu commit'ten sonra ilk kez çalıştırılacak.
- **v1.1 (28 Kasım 12:50):** G2 ön kayıt eki — MVTec ayrı grup olarak eklendi; kısmi hücre düzeltmesi.
- **G2 ön kayıt eki zaman damgası:** commit `fd67598641a836df1def30aeb3c672225fdefb58` (28 Kasım 2026, ~12:45); MVTec G2 skorları bu commit'ten sonra üretilecek.
- **v1.2 (28 Kasım 17:55):** G3 ön kaydı (§6d): PatchCore WRN-50 + PaDiM ResNet18, ayarlar sabit.
- **G3 ön kayıt zaman damgası:** commit `012f9e8e6f3558ca0ebb0ea87427b278045f10e8` (28 Kasım 2026, ~17:54); G3 skorları bu commit'ten sonra üretilecek.
- **v1.3 / G1 ön kayıt zaman damgası:** commit `8743108b913c643cc322d2e027ad06a4ad5bd9e5` (29 Kasım 2026, ~17:30); `analyze_g1.py` bu commit'ten sonra ilk kez çalıştırılır.
- **v1.4 / W11 ön kayıt zaman damgası:** commit `fe2183d` (29 Kasım 2026 18:31:56 +0300); çıktı dosyası 18:33:30'da üretildi (commit'ten sonra).
- **v1.5 / 6g ön kayıt zaman damgası:** commit `ecf15115c7d241af12371574394b882da1f7c1b9` (30 Kasım 2026, ~13:37); PatchCore VisA koşusu bu commit'ten sonra başladı.
- **v1.6 / W4 (6h) ön kayıt zaman damgası:** commit `389c81ec0029132b42486f93dd8e20cb55a0de59` (30 Kasım 2026, ~17:12).
- **v1.7 / W8 (6i) ön kayıt zaman damgası:** commit `59e9a13294f5f5850786addd1bf035c8e66a3f8f` (30 Kasım 2026, ~17:20).
- **G3 öz-kontrol düzeltmesi (30 Kasım ~09:40, hiçbir G3 skoru üretilmeden):** (1) `run_g3_detectors.py`'de torchvision v2 dönüşümü numpy diziyi yeniden boyutlandırmadan geçiriyordu (görüntüler özgün çözünürlükte, ör. 900 px işleniyordu; PaDiM bellek taşması, PatchCore 113×113 yama). Düzeltme: `ToImage` önce, `Resize(256)` sonra; öz-kontrole "görüntü başına 1024 yama" doğrulaması eklendi. (2) PatchCore öz-kontrol ölçütü: bankada kendisi olan görüntünün skoru tam 0 olmuyor (anomalib öklid uzaklığını |x|²+|y|²−2xy ile hesaplıyor; yuvarlama + karekök → 0.14 gözlendi, LOO skoru 41.5). Ölçüt "< 1e-3" yerine "LOO skorunun %1'inden küçük" yapıldı. Ön kayıtlı protokol (ayarlar, LOO tanımı, değerlendirme) değişmedi.
- **G3 öz-kontrol, ikinci tur (30 Kasım 09:33):** PatchCore PASS (görüntü başına 1024 yama, coreset oranı 0.100). PaDiM: ortalama farkı 1.7e-6, ters kovaryans göreli farkı 1.00e-3, görüntü skoru 8.647208 (anomalib) vs 8.647322 (bizim; göreli fark 1.3e-5). Ters kovaryans eşiği (1e-3) sınırda aşıldı: anomalib kovaryansı float32, biz float64 hesaplıyoruz. Eşik 1e-2'ye çekildi; belirleyici ölçüt skorların özdeşliği (≤ 1e-3 göreli), o değişmedi. Hiçbir G3 skoru üretilmeden yapıldı.
- **v1.8 / B1 (6j) post-hoc kontrol ön kaydı (2 Aralık 2026):** eşleşmiş %10 FAR recall, normal ışık vs kayma, aynı hücrelerde; script commit'ten sonra çalıştırılır.
- **v1.9 / 6k (2 Aralık 2026):** sabit k kusurlu öğe ile kirlenme (W11 takibi, hakem M5); script commit'ten sonra çalıştırılır.
- **v2.0 / 6l (2 Aralık 2026):** istasyon kabul kuralı ve global/özgül riskler; Kısım B commit'ten sonra çalıştırılır.
- **v2.1 / 6m (2 Aralık 2026):** Stage 3–4 analizleri disjoint Hybrid Gate ile; script commit'ten sonra çalıştırılır.
- **v2.2 / 6n (2 Aralık 2026):** S4c Faz I p-chart temel çizgileri ve W3 seçici doğrulaması disjoint Hybrid Gate ile; script commit'ten sonra çalıştırılır.
- **v2.3 / 6o (2 Aralık 2026):** dedektör AUROC tablosu, yayımlanmış ve yeniden üretilmiş değerlerle; script commit'ten sonra çalıştırılır.
- **v2.4 / 6p (2 Aralık 2026):** Stage 4 kartları eşleşik medyan ANOS0'da; script commit'ten sonra çalıştırılır. Kapsam bu noktada donduruldu (yazar kararı): sonraki ekler yalnızca istasyon deneyi.
- **v2.5 / 6q (16 Aralık 2026):** Stage 4 izleme, yalnızca Aşama 2'de kabul edilen istasyonlarda (kabul koşullu 6p); kapsam dondurmasının yazar onaylı istisnası. Script commit'ten sonra veri üzerinde çalıştırılır.
- **v2.6 / 6q-d1 (16 Aralık 2026):** 6q ilk çalıştırması öz-kontrolde durdu (6p'nin sıralanmamış hücre sırası geri getirilemiyor); hücre sırası sabitlendi, öz-kontrol yeniden tanımlandı; görülen kısmi sonuçlar (VisA, KSDD2) kayda geçirildi; karar kuralı değişmedi.
- **v2.7 / 6p-d1 (16 Aralık 2026):** 6p yeniden üretim düzeltmesi: sabit hücre sırası, sonuç `matched_anos0_6p_sorted.json`; orijinal 6p sonucu korunur.
- **v2.8 / 6r (18 Aralık 2026):** Stage 4 düşük FAR hedefinde (q = 0,99), kabul koşullu, sentetik istasyonlar; kapsam dondurmasının yazar onaylı istisnası. Script commit'ten sonra ilk kez çalıştırılır; kayıttan önce görülen öz-test çıktısı 6r'de açıklanmıştır.
