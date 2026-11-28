# Cluedo RL — Phase 02: Eşleştirilmiş değerlendirme ve pilot

Tarih: 28 Kasım 2026. Çalışma dalı: `fix/core-correctness`.
Bu faz model eğitmez; mevcut PPO'nun eğitim katkısını araştırmak için ölçüm altyapısı kurar.

## 1. Sonuç

- Yeni `cluedo_rl.paired_evaluation` komutu mevcut PPO, aynı mimarinin eğitilmemiş hali ve mevcut bilgi kazancı ajanını eşleştirilmiş başlangıç koşullarıyla çalıştırır.
- 3/4/6 oyuncu × 2 oda senaryosu × 3 politika = **18 pilot oyun** tamamlandı. Oyun yürütme sürelerinin toplamı **44,47 saniye**.
- 19 yeni test senaryosuyla tüm suite **106 passed in 57.47s**.
- Başlangıçta koruma altına alınan **25/25** mevcut model/checkpoint/JSON/JSONL/benchmark dosyasının SHA-256 değeri değişmedi.
- Mevcut PPO ile eğitilmemiş ağın tam olay geçmişi 6 eşleştirilmiş koşulun **4'ünde farklı**. Galibiyet sonucu bu pilotta bu iki yaklaşım arasında farklılaşmadı.
- Bu örneklem PPO'nun üstünlüğünü göstermiyor; üstün olmadığına dair istatistiksel kanıt da oluşturmuyor. Her hücrede yalnız bir oyun, tek test koltuğu ve tek başlangıç koltuğu var.

Eğitim, yeni bağımlılık kurulumu, checkpoint migration, commit, push veya merge yapılmadı. İzinli mevcut optimizer smoke testi tam pytest suite'i içinde, geçici checkpoint ile çalıştı.

## 2. Dosyalar ve mevcut çalışmayla ilişki

Bu fazda eklenenler:

| Dosya | Görev |
|---|---|
| [cluedo_rl/paired_evaluation.py](cluedo_rl/paired_evaluation.py) | Konfigürasyon, ortak vaka planı, oda erişimi, bağımsız reveal RNG, oyun/karar metrikleri, eşleştirilmiş özetler ve CLI |
| [tests/test_paired_evaluation.py](tests/test_paired_evaluation.py) | 9 test fonksiyonunda 19 senaryo |
| [reports/phase02_pilot.json](reports/phase02_pilot.json) | Ham pilot karar kayıtları, özetler, paired karşılaştırmalar ve provenance |
| [PHASE_02_REPORT.md](PHASE_02_REPORT.md) | Bu rapor |

`README.md:132` bölümüne komut, protokol ve yorumlama sınırları eklendi.

Phase 01 kaynak değişiklikleri ve testleri başlangıçta zaten commit edilmemiş durumdaydı; bu faz onları yeniden düzenlemedi. Eski `evaluation.py`, mevcut `evaluate` CLI'ı, oyun/ajan/model API'leri ve frontend değiştirilmedi. Çalışma mevcut dalda bırakıldı; main HEAD değişmedi.

**Başlangıç dosya durumu:** Önceki konuşmada adı geçen `PROJECT_STATUS.md` ve `PHASE_01_REPORT.md`, bu fazın başında proje kökünde mevcut değildi. Bu çalışmada silinmediler veya yeniden oluşturulmadılar. Phase 01 kodu ve 51 regression senaryosu yerindeydi.

## 3. Karşılaştırma protokolü

### 3.1 Üç politika

1. **ppo:** `models/cluedo_ppo.pt` salt okunur yüklenir; deterministik argmax ile karar verir.
2. **untrained:** Güncel checkpoint ile aynı `hidden` boyutunda yeni ActorCritic kurulur. Başlangıç ağırlıkları baseline_seed=71 ile bellekte üretilir; checkpoint kaydedilmez ve optimizer çalışmaz. Başlangıçtaki policy residual sıfırdır, mevcut `32 × information_gain` önceliği korunur.
3. **info:** Mevcut `BeliefAgent`; yaklaşık bilgi kazancını en yükseğe çıkarır, yakın eşitliklerde kendi seeded RNG'siyle seçim yapar.

Dolayısıyla eğitilmemiş ağ **rastgele bir politika değildir**. PPO-untrained karşılaştırması aynı inference yolu ve deterministik seçimle eğitim katkısını inceler. Info karşılaştırmasında yakın eşitlik toleransı ve rastgele eşitlik çözümü de davranış farkı yaratabilir.

Ağ oluşturma Torch CPU RNG'sini dışarıda değiştirmez. Model ağırlıkları güncellenmez. Bütün politikalar aynı belief motorunu, parçacık/sweep ayarlarını ve güvenli suçlama kurallarını kullanır.

### 3.2 Ortak vaka planı

`paired_evaluation.py:34,63,77`:

- Vaka anahtarı: oyuncu sayısı / rakip türü / oda senaryosu / seed indeksi.
- Oyun seed'i: `base_seed + players*100000 + index*1009`.
- Test koltuğu: `index % players`; başlangıç oyuncusu: `(index // players) % players`.
- Test ajanı seed'i: `game_seed+100`; rakip p seed'i: `game_seed+p+1`.
- Aynı vakada bütün politikalara aynı başlangıç dağıtımı verilir; dağıtım SHA-256'sı ile bu ayrıca doğrulanır.
- Oda senaryoları aynı seed indekslerini kullanır. Oda senaryoları bu nedenle birbirinden bağımsız seed örnekleri değildir.
- Ağ politikalarının yürütme sırası vakalar arasında döndürülür; sürelerde sistematik ilk-çalıştırma etkisini azaltmayı amaçlar.

Her oyuncu sayısında `games` değerinin oyuncu sayısının katı olması test koltuklarını; karesinin katı olması bütün test/başlangıç koltuğu kombinasyonlarını dengeler. Gerçek dağılımlar ve denge bayrakları JSON'da yer alır; pilot dengeliymiş gibi sunulmaz.

### 3.3 Reveal ve oda erişimi

`paired_evaluation.py:84,95`:

- `all`: bütün odalar erişilebilir.
- `fixed3`: yalnız kart ID 12/13/14; CLI destekler, bu pilotta çalıştırılmadı.
- `rotating3`: global turun round'u, oyuncu koltuğu ve oyun seed'ine bağlı, önceden belirlenen dönen üçlü oda kümesi.
- Oda planı her oyuncuya uygulanır ve politikadan bağımsızdır. Erişim planında gizli kartlara bakılmaz. Bu plan fiziksel harita/zar simülasyonu değildir.
- Reveal politikası önce aynı oyuncuya daha önce gösterilen uygun kartları tercih eder, uygun kümede eşit olasılıkla seçer. Rastgelelik `seed/turn/actor/responder` bağlamına bağlı ayrı RNG'den gelir.
- Böylece farklı önceki sorular paylaşılan bir reveal RNG akışını kaydırmaz. Aynı bağlam ve aynı uygun küme aynı seçimi verir.

Bu, mevcut oyunun repeat-preferred uniform reveal davranışının koşullu dağılımını korur; üretimdeki tek Game RNG'sinin birebir çekiliş sırasını taklit etmez. Politikalar farklı soru seçtikçe sonraki View'lar ve ajanların MCMC/tie-break RNG tüketimleri doğal olarak farklılaşabilir. Deney, farklı politikaların bütün gelecek rastgele kararlarını özdeş kıldığı iddiasında değildir.

### 3.4 Ölçülen metrikler

`paired_evaluation.py:119,186`:

- Galibiyet, beraberlik, süre/tur limiti, test ajanının yanlış suçlamaları ve toplam oyun turu.
- Test ajanının kendi karar sayısı; kazandığı oyunlarda çözüm için gereken kişisel tur sayısı.
- Kendi sorusundan hemen önce ve callback sonrası belief entropisi; farkı nat cinsinden kaydedilir.
- `act` süresi ve `after_suggestion` callback süresi ayrı ayrı; toplamlarının ortalaması/p95'i özetlenir. Belief oluşturma, güncelleme ve sertifikasyon bu sürelere dahildir.
- Ayrı oyuncu/rakip/oda/politika hücreleri için Wilson %95 galibiyet aralığı.
- Eşleştirilmiş vakalarda yalnız PPO kazandı, yalnız baseline kazandı, ikisi kazandı, ikisi de kazanamadı sayıları.
- Her iki politikanın da kazandığı vakalarda kişisel tur farkı.

**Yorumlama:** Entropi farkı, sorunun gerçekleşmiş yanıtının ardından ölçülen farktır; beklenen bilgi kazancı veya doğrudan nedensel politika değeri değildir. İşaretli tutulur. Koşullu bir gerçekleşmede exact posterior entropisi de artabilir; MCMC buna örnekleme gürültüsü ekler. Soru sonrası callback yeni sertifikasyon/güncelleme yapabilir; ölçüm bunun sonuçlarını okur. Ölçüm için fazladan `prepare/update` çağrısı yoktur.

Kazanma turu ortalaması yalnız kazanılan oyunlara koşulludur. Kaybeden bir ajanın erken oyun bitişi “daha hızlı çözüm” sayılmaz. Son belief entropisi özellikle `last_observed_entropy_nats` diye adlandırıldı; oyun sonunda ek bir belief güncellemesi yapılmadı.

## 4. Pilot ayarları ve sonuçları

Çalıştırılan komut:

```powershell
python -B -m cluedo_rl.paired_evaluation --output reports/phase02_pilot.json --games 1 --players 3 4 6 --scenarios all rotating3 --particles 24 --sweeps 8 --max-turns 60
```

Base seed=910000; baseline seed=71. Rakiplerin tamamı bilgi kazancı ajanı.
Her hücrede `index=0`: test koltuğu=0, başlangıç oyuncusu=0. Oyun seed'leri 1210000, 1310000 ve 1510000.
CPU, tek Torch thread'i; Python 3.12.7, NumPy 1.26.4, PyTorch 2.8.0+cpu.

### 4.1 Galibiyetler — her hücrede yalnız 1 oyun

| Oyuncu / belief | Oda senaryosu | PPO | Eğitilmemiş | Info |
|---|---|---|---|---|
| 3 / exact | Tüm odalar | 0/1 | 0/1 | 1/1 |
| 3 / exact | Dönen üç oda | 1/1 | 1/1 | 1/1 |
| 4 / MCMC | Tüm odalar | 0/1 | 0/1 | 0/1 |
| 4 / MCMC | Dönen üç oda | 0/1 | 0/1 | 0/1 |
| 6 / MCMC | Tüm odalar | 1/1 | 1/1 | 1/1 |
| 6 / MCMC | Dönen üç oda | 0/1 | 0/1 | 0/1 |

Bütün 18 oyunda test ajanının yanlış suçlaması=0, beraberlik=0, tur limitine ulaşma=0. Bu, yanlış suçlamanın her olası durumda imkânsız olduğunun deneysel ispatı değildir; güvenli suçlama mekanizmasının bu pilotta ihlal edilmediğini gösterir.

n=1 için Wilson aralığı 0/1'de yaklaşık [0; 0,7935], 1/1'de [0,2065; 1]'dir. Sonuçlar çok belirsizdir; oyuncu sayıları birleştirilerek genel başarı oranı çıkarılmadı.

### 4.2 Davranış ve süre bulguları

- PPO ve eğitilmemiş ağın olay geçmişleri iki 3 oyunculu ve iki 6 oyunculu koşulda farklılaştı: **4/6 vaka**. Eğitim kararları değiştirmiştir; bu bulgu tek başına daha iyi karar verdiğini göstermez.
- 3 oyuncu/tüm odalar koşulunda PPO ve eğitilmemiş ağ kaybetti, info kazandı. PPO'nun kaybettiği oyunda toplam 18 tur, eğitilmemişte 15 tur, info'da 19 tur görüldü. Daha az toplam tur burada üstünlük değildir.
- 3 oyuncu/dönen odalar koşulunda üç politika da kendi 5. turunda kazandı.
- 4 oyunculu iki koşulda oyunlar yalnız 2 global turda, test ajanı bir karar verdikten sonra bitti. Bu seed karşılaştırma için çok sınırlı bilgi taşır; sonuç çoklu seed ile sınanmalıdır.
- 6 oyuncu/tüm odalarda üç politika da kendi 4. turunda kazandı. PPO soru başına ortalama entropi farkı 0,8801 nat, eğitilmemiş ve info 1,3251 nat oldu. Bu tek gerçekleşmeden kalite sıralaması çıkarılamaz.
- 6 oyuncu/dönen odalarda üç test politikası da kaybetti. PPO oyununda 24, diğerlerinde 26 global tur görüldü.
- PPO için hücre bazında ortalama `act+callback` süreleri yaklaşık **105–213 ms** aralığındaydı. Bu sayılar particles=24/sweeps=8 pilot ayarına ve mevcut makine yüküne aittir; dashboard'un varsayılan daha yüksek ayarlarının gecikme ölçümü değildir.

**Çıkarım:** Bir sonraki eğitim için ölçülmüş bir galibiyet avantajı henüz yok. Daha fazla eğitim başlatmaktansa önce koltukları dengeli, çoklu seed'li değerlendirme yapılması mantıklıdır. Bu bir sonraki deney önerisidir; çalıştırılmış sonuç değildir.

## 5. Test ve doğrulama

Yeni testler (`tests/test_paired_evaluation.py`):

| Test | Doğrulanan davranış |
|---|---|
| Schedule | Aynı config aynı vakaları üretir; 3 oyuncu/9 vakada bütün koltuk/başlangıç çiftleri kapsanır |
| Geçersiz config, 11 varyant | Oyuncu sayısı, tekrar, boş küme, bool, seed, particles, sweep, tur, rakip ve senaryo girişleri oyun başlamadan reddedilir |
| Oda planı | Her zaman yasal ve boş olmayan oda kümesi; sabit/dönen/tüm oda davranışı |
| Reveal | Önceden gösterilen kart önceliği; araya başka çağrı girince sonuç değişmez |
| Eğitilmemiş baseline | Aynı hidden mimarisi, sıfır policy residual, beklenen prior logits; orijinal model ve Torch RNG korunur |
| Tek vaka replay | Zaman alanları dışında aynı kayıt; ayrıca entropy ölçümü olmayan sade oyun döngüsüyle aynı olay hash'i |
| Paired suite | Üç politika aynı başlangıç dağıtımı; model değişmez; aynı sıfır-residual politikalar aynı trace'i üretir |
| Özetler | Exact/MCMC oyuncu sayıları aynı havuzda birleştirilmez |
| Dosya yazımı | Geçerli JSON; mevcut dosyanın üzerine yazılmaz |

Çalıştırmalar:

```text
python -B -m pytest -q -p no:cacheprovider tests/test_paired_evaluation.py
19 passed in 8.81s

python -B -m pytest -q -p no:cacheprovider
106 passed in 57.47s
```

Tek vaka testi ilk çalıştırmadan sonra sade kontrol döngüsüyle güçlendirildi; son tam suite bu sürümü de kapsadı. Mevcut 87 test (dashboard HTTP/Companion/oyun gizliliği/oda maskeleri/checkpoint ve izinli geçici optimizer smoke dahil) geçti.

Pilot JSON'u ayrıca denetlendi: 18 kayıt, 6 eşleştirilmiş vaka, her vakada üç farklı politika, aynı dağıtım hash'i, her soruda izinli oda ve çalışan modül kaynaklarıyla aynı provenance hash'leri doğrulandı.

Aynı çıktı yoluyla CLI tekrar çağrıldığında **oyun başlatmadan hata verdi**:

```text
Output already exists; choose a new path to preserve previous results
```

Bu koruma ayrıca Python dosya yazıcısında exclusive-create ile uygulanır. Timestamp ve ölçülen sürelerin bit düzeyinde tekrar üretilebilir olduğu iddia edilmez; oyun seed'leri, politika ayarları, model/kaynak hash'leri ve zaman dışındaki oyun kayıtları yeniden üretilebilirlik hedefidir.

## 6. Bilgi sınırı ve provenance

Ajanlar yalnız kendi `Game.view(actor)` nesnelerini alır. Reveal callback'i yalnız yanıtlayanın View'ını ve uygun kartları alır. Başlangıç dağıtım hash'i hakem tarafında hesaplanır; eller/zarf model girdisine eklenmez. Raw JSON karar kayıtlarında soru kartları ve test ajanının belief istatistikleri vardır; rakip elleri ve zarf açıkça yazılmaz.

Provenance içinde checkpoint SHA-256, bütün `cluedo_rl/**/*.py` kaynak hash'leri, commit/branch/dirty status, çalışma ortamı, seed'ler ve deney protokolü bulunur. Kaynak hash'leri önemlidir: çalışma henüz commit edilmediği için HEAD tek başına yürütülen kodu tanımlamaz.

İki oyun aynı koşullarda üretilse de Phase 01 oturum UUID'si farklı olabilir. Trace karşılaştırması UUID yerine kural olayları üzerinden yapılır.

Dağıtılan model SHA-256:

```text
b03032575b3e494c27791286044f4ffc864cf4fdecec148652e0febdd32183e8
```

Yeni pilot JSON SHA-256:

```text
6d2e631477895b1784d61eb7bb726ea49c8d0a263f27955b00b05dff101b3078
```

### 6.1 Önceden mevcut dosyalar: 25/25 değişmedi

Başlangıç ve son SHA-256 değerleri eşittir. Yeni pilot bu tabloya dahil değildir; başlangıçta yoktu.

| Dosya | Başlangıç = son SHA-256 | Durum |
|---|---|---|
| `models/cluedo_ppo.pt` | `b03032575b3e494c27791286044f4ffc864cf4fdecec148652e0febdd32183e8` | Aynı |
| `models/model_card.json` | `fe92e114ee63894fa77fcab245140a804c19100f283c9e4bbd11bb4ca647f422` | Aynı |
| `reports/final_info.json` | `5943a5ee145c6efa94827f01f877fbd6773fe13fe0a5627703eb973d06882b54` | Aynı |
| `reports/final_rl.json` | `22a520b2d766e8541e68d8961b14bada0773240d34d3035a34dfccaf690a67e5` | Aynı |
| `reports/training_metrics.jsonl` | `17e3c1f892e4a3d40746fe1180461e33efcace821665d4c708b0215ba59dc4f2` | Aynı |
| `reports/validation_exact_final.json` | `0dbe37028ae88f43ff7b1ac82be6934ecb3dd2de3b5fa2091776ccc8e19693a3` | Aynı |
| `reports/validation_exact_mid.json` | `1350608e20d04ea89c6a759c72d42454ab49aef8a5cea2ba1a11d4784df3ee17` | Aynı |
| `reports/validation_mcmc.json` | `a9e4c562354f3d575a07aeccd2b1aadc1a66236aa320c8c48314838bda487c5f` | Aynı |
| `runs/exploratory_info.json` | `2721fd396bd428a571f8d0ac4100fab6a8ce76b4697188986b03bfe953de2237` | Aynı |
| `runs/four_player_game.json` | `2685a012a625cc45014327ca960380ecc576d9dd3c47f353e752ed8b72ea6da7` | Aynı |
| `runs/six_player_game.json` | `a8934765a4cac028e55258af513c18a68213177b7634ed4e874132b72b960c5e` | Aynı |
| `runs/validation_mcmc.json` | `92cde47c5c223918e14ca39805d385be3aeebc1af2fde124797c83c865152f47` | Aynı |
| `runs/browser-check/browser-session.json` | `bc26fb4caf39d205186b003939b2396c1c824dd2e8a4d900adf41d8ddb15bbbb` | Aynı |
| `runs/candidates/exact_mid.pt` | `2d28b38dd14fc9c750809c86506685ff98ce10a8c6058b0f881f60658e3253e6` | Aynı |
| `runs/candidates/mcmc.pt` | `35753f941ab9c2b73ad9ad1f8089f7342b7dba8fd564c161da31dc83f844a2ad` | Aynı |
| `runs/exact_ppo/config.json` | `d28b325fef640acec86bde7f390a1f29a3accb84663a6dadb9f3bf978ee834da` | Aynı |
| `runs/exact_ppo/latest.pt` | `76e272fb13a3ff9c945bb1177eeb135fdb71700bfc7e8e9030d23440839a31d0` | Aynı |
| `runs/exact_ppo/metrics.jsonl` | `17e3c1f892e4a3d40746fe1180461e33efcace821665d4c708b0215ba59dc4f2` | Aynı |
| `runs/ppo/config.json` | `a6f657949aaee40689854a3738d803573b8fd7689e0ff92f8150082e72a44b0e` | Aynı |
| `runs/ppo/latest.pt` | `94f7900a8067b16b5e7de29133bf5edc5c4a9abb39657c940e7a0df2605c8732` | Aynı |
| `runs/ppo/metrics.jsonl` | `6cd13c17d690f4fa0dcea7883c5b17d433a750ad1e24178ef1f8a2c77713d2ad` | Aynı |
| `runs/starter/config.json` | `08f4cf8700c86862fb93d3d8e615c0eb73d22be394e76fa449a4803bb391764a` | Aynı |
| `runs/starter/latest.pt` | `6b7b704ae40bc9bf8e56d6ea96d135f43ed00e18847003718d09b5986bd25963` | Aynı |
| `runs/starter/metrics.jsonl` | `7779e3eae33f6f86b28b46b1baf0b9f5edaaac6cbfa9d08be30b856b0a225535` | Aynı |
| `BENCHMARK.md` | `a7d002b4de6ebf436466f28261514d66d3bdbf673666f1d3419b34f0221ba964` | Aynı |

## 7. Git teslim durumu

`git diff --check` geçti. Mevcut main ve HEAD aynı kaldı:

```text
5e033e5900a17f0e60c7d039347ea58054be06e6
```

`git diff --stat` (Phase 01'den kalan değişiklikler dahil, untracked dosyalar hariç):

```text
 README.md              | 29 +++++++++++++++++++++++++++++
 cluedo_rl/belief.py    | 39 +++++++++++++++++++++++++++++++++++++--
 cluedo_rl/dashboard.py | 14 +++++++++++---
 cluedo_rl/game.py      | 36 +++++++++++++++++++++++++++++++++---
 cluedo_rl/policy.py    | 48 +++++++++++++++++++++++++++++++++++++++++++-----
 5 files changed, 153 insertions(+), 13 deletions(-)
```

Teslimde `git status --short --branch`:

```text
## fix/core-correctness
 M README.md
 M cluedo_rl/belief.py
 M cluedo_rl/dashboard.py
 M cluedo_rl/game.py
 M cluedo_rl/policy.py
?? PHASE_02_REPORT.md
?? cluedo_rl/paired_evaluation.py
?? reports/phase02_pilot.json
?? tests/test_core_correctness.py
?? tests/test_paired_evaluation.py
```

Hiçbir dosya stage edilmedi. Phase 01'in dört kaynak dosyası ve test dosyası başlangıçta zaten dirty/untracked idi; Phase 02 bu dosyaları değiştirmedi.

## 8. Sonraki adım

Öncelik, eğitim başlatmadan **3 oyunculu exact yolda 9 vaka/hücre** ile değerlendirmeyi genişletmek: iki oda senaryosu ve üç politika için 54 oyun eder; bütün test/başlangıç koltuğu çiftlerini kapsar. Bir kez 9 vaka çalıştırmak güçlü istatistiksel sonuç için tek başına yeterli değildir; bu yalnız daha dengeli ilk genişletme adımıdır.

Sonra 4 ve 6 oyuncu deneyleri, daha yüksek particles/sweeps ve ayrı bütçelerle planlanmalıdır. MCMC sonuçları farklı örnekleme bütçelerine hassassa önce belief kalibrasyonu araştırılmalı; exact yolda da PPO avantajı görülmüyorsa reward/policy hedefleri incelenmelidir. Bu deneyler bu fazda otomatik çalıştırılmadı.

Companion'da soru-cevap sonrası elenen ihtimalleri görselleştirme ve gerçek Steam oyunu oturumunu elle replay etme, ayrı ürün doğrulama adımı olarak sırada kalır. Mevcut arayüz bu fazda değiştirilmedi.

