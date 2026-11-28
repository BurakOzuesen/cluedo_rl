# Cluedo RL

Zarla hareketi soyutlayan, 3–6 kişilik Cluedo simülasyonu ve bilgi çıkarımıyla desteklenmiş **gerçek PPO eğitimi**. Karakter, silah ve oda seçimi birlikte optimize edilir. Başkalarının soruları, cevap sırası, cevap veremeyen oyuncular ve gizli kart gösterimleri bilgi modeline işlenir.

## Görsel arayüz ve Steam yardımcısı

```powershell
python -m cluedo_rl dashboard
```

Windows'ta [start_dashboard.bat](start_dashboard.bat) dosyasına çift tıklamak da aynı arayüzü açar. Tarayıcı otomatik açılır; başlangıç adresi `http://127.0.0.1:8765`. Port doluysa sonraki boş port seçilir ve açılır; kesin adres komut penceresinde yazılır. Sunucu bu bilgisayarda çalışır. Durdurmak için komut penceresinde Ctrl+C kullanın. Farklı başlangıç portu: `--port 8766`; tarayıcıyı otomatik açmadan çalıştırmak için `--no-open`. Hazır model yerine başka checkpoint: `--checkpoint runs/strong/latest.pt`.

**Simülasyonu izle:** Yeni oyun başlatın, bakış açısını seçin ve “Bir tur ilerle” veya “Otomatik oynat” düğmesini kullanın. Arayüz seçili oyuncunun elini, kamuya açık akışı, bu oyuncunun görebildiği kartları, olası çözümleri, PPO'nun soru sıralamasını ve sahiplik defterini gösterir. Gizli gerçek eller veya zarf tahmin girdisine eklenmez. Oyun bittiğinde gerçek zarf açıklanır. Oda görünümü olasılık ve erişim panosudur; gerçek fiziksel konumları göstermez. Oda kısıtını değiştirmek, seçili oyuncunun otomatik oynarken gerçekten soracağı soruları da sınırlar; diğer oyuncuların erişimi kendi bakış açılarından ayrı ayarlanır.

**Steam yardımcısı — elle giriş:**

1. Steam oyununu açın, yanına tarayıcıdaki “Steam yardımcısı” sekmesini alın.
2. Oyuncuları **soruları çürütme sırasıyla** tanımlayın. Kendi koltuğunuzu, kendi elinizi ve her oyuncunun kart sayısını girin. 18 kart oyunculara dağıtılmış olmalı; üç kişide herkesin altı kartı vardır.
3. Steam'de sorulan her soruda soranı, karakteri, silahı, odayı ve **ilk cevaplayanı** girin. Arada cevap veremeyen oyuncular masa sırasından çıkarılır. Kimse cevaplayamadıysa ilgili seçeneği kullanın. Başkaları arasındaki gizli kart “Bilinmiyor” kalmalıdır. Size gösterilen veya sizin gösterdiğiniz kartı biliyorsanız ayrıca girin.
4. “Bu tur nereye gidebilirim?” bölümünde erişim kuralını seçip uygulayın. **“Yalnızca seçtiğim odalara gidebilirim”** modunda “Seçimi temizle”ye basıp örneğin 1, 2 ve 3 numaralı odaları seçin: ajan 108 karakter/silah/oda sorusu arasından bu üç odadan birini tercih eder. **“Seçtiğim odalar yasak”** modunda örneğin 4 ve 5'i işaretleyin: kalan yedi oda kullanılabilir. Tek odayı zorlamak için izin modunda sadece o odayı seçin. “Soruyu gözlem formuna aktar” yalnızca formu doldurur; Steam'de soruyu sorup cevabı gördükten sonra gözlemi ekleyin.
5. Suçlamaları ve doğru/yanlış sonucunu da kaydedin. Hatalı bir kayıt için “Son kaydı geri al” kullanın. Çelişkili giriş reddedilir ve önceki oturum korunur.

“Zarf olasılığı” en olası çözümün mantıksal dağılımdaki oranıdır. “Politika seçim ağırlığı” PPO'nun yasal kararlar arasındaki olasılığıdır; sorunun doğru çözüm olma olasılığı değildir. Beklenen bilgi kazancı soru cevabının ne kadar belirsizlik azaltabileceğini yaklaşık ölçer. Yasal oda filtresi çalışma anında uygulanır; model zarla hareket veya yol bulma için eğitilmemiştir. Kesin suçlama yalnızca mantıksal doğrulamadan sonra önerilir.

Her odadaki **“Ajanın oda ağırlığı”**, o odada sorulabilecek bütün yasal soruların politika ağırlıklarının toplamıdır. “ÖNERİ” rozeti, ajanın seçtiği en yüksek puanlı karakter/silah/oda sorusunun odasını gösterir. Bu rozetin odası, toplam ağırlığı en yüksek odayla aynı olmak zorunda değildir: tek bir güçlü soru, başka odalardaki çok sayıda daha düşük ağırlıklı sorudan daha iyi sıralanabilir. **“Zarfta olma olasılığı”** ise suç mahalli tahminidir; erişim kısıtı bu tahmini değiştirmez. Gidemediğiniz bir oda hâlâ gerçek çözüm olabilir. Yeni oda kısıtları kart inançlarını değiştirmeden, karar seçilmeden önce eylem maskesine uygulanır. Mevcut checkpoint yeniden eğitim gerektirmeden kullanılabilir. Bütün odalar kapalıysa soru önerilmez; otomatik simülasyon ilgili oyuncunun sırasında durur. Mantıksal olarak doğrulanmış suçlama oda soru filtresinden bağımsızdır.

Gerçek oyun kaydı bu tarayıcıda otomatik saklanır ve sayfa/sunucu yeniden açıldığında geri yüklenir. “Kayıt indir” ve “Kayıt yükle” JSON ile taşıma sağlar; dosya kendi elinizi ve gözlemlerinizi içerir. Kart adları dil/baskı nedeniyle farklıysa “Kart adlarını eşleştir” bölümünde klasik kart yuvalarının görünen adlarını değiştirebilirsiniz. Bu eşleştirme ekstra kart veya farklı kural seti eklemez. Bu sürüm Steam ekranını otomatik okumaz veya Steam'e tıklama göndermez; kayıtları girip önerilen hamleyi oyunda siz uygularsınız.

Arayüz ek web bağımlılığı istemez. İsteğe bağlı tarayıcı kabul kontrolü, Playwright ve yerel Edge/Chromium mevcutsa `python scripts/check_dashboard.py` ile çalışır.

## Hızlı başlangıç

Python 3.10+ gerekir. Çalışma dizininde:

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
python -m cluedo_rl play
```

Hazır eğitilmiş modelle oynamak veya oyunu izlemek:

```powershell
python -m cluedo_rl play --checkpoint models/cluedo_ppo.pt --human 0 --hints
python -m cluedo_rl play --checkpoint models/cluedo_ppo.pt --seed 21 --log runs/game.json
```

Hazır checkpoint üç kişilik oyunda 256 oyunla eğitilmiştir. İki ana eğitim koşusunda toplam 512 oyun oynandı; model, üç checkpoint arasında ayrı doğrulama tohumlarıyla seçildi. Eğitim ayarları, modelin SHA-256 özeti ve seçim ayrıntıları [model kartında](models/model_card.json), seçilen koşunun metrikleri [eğitim kaydında](reports/training_metrics.jsonl) bulunur. Hazır model, daha uzun eğitim ve değerlendirmeyle geliştirilebilecek bir başlangıç politikasıdır.

`--human 0` ilk oyuncuyu insan yapar. Kart menüsünde `s 1 2 3` bir soru, `a 1 2 3` bir suçlamadır; numaralar karakter/silah/oda listelerinde ayrı ayrı 1'den başlar. Soruya cevap aldıktan sonra aynı turda suçlama yapılabilir. İnsan oyuncu başka bir oyuncuya göstereceği uygun kartı da seçebilir. Oyunu izlerken yalnızca `--viewer` koltuğunun erişebildiği özel bilgi gösterilir. Zarf oyun sonunda açıklanır.

`--hints`, izleyicinin erişebildiği bilgiye göre en olası beş zarfı ve yaklaşık olasılıklarını gösterir. Bu yüzdeler sonlu örneklerden gelir; kesinlik kanıtı ayrıca belirtilir. Python tarafında aynı liste `Belief.hypotheses()` ile alınabilir.

## Oyun kuralları

- 6 karakter, 6 silah, 9 oda; zarfta her kategoriden tam bir kart.
- Kalan 18 kart, olabildiğince eşit dağıtılır; 4 ve 5 oyuncuda farklı el büyüklükleri desteklenir.
- Oyuncu her tur istediği odada, istediği karakter ve silah için soru sorabilir. Kendi elindeki kartları kullanarak soru sorması da yasaldır.
- Diğer oyuncular sırayla kontrol edilir. İlk uygun oyuncu tam bir kart gösterir; sonraki oyuncular sorgulanmaz. Geçen oyuncular ve cevap verenin kimliği herkese açıktır. Kartı yalnızca soran ve gösteren görür.
- Birden fazla uygun kart varsa gösterilecek kart seçilebilir. Varsayılan savunma, aynı sorana daha önce gösterilmiş uygun kartı tekrar göstererek bilgiyi saklar.
- Tur başında veya soruya cevap aldıktan sonra suçlama yapılabilir. Yanlış suçlayan soru sorma hakkını kaybeder ama kart göstermeye devam eder. Doğru suçlama kazanır. Son aktif oyuncu otomatik kazanmaz; doğru suçlama yapmalıdır.
- `--max-turns` eğitim/değerlendirme süresini sınırlar; bu sürede kazanan çıkmazsa beraberlik kaydedilir. Tüm oyuncuların yanlış suçlaması da kazanan olmadan bitirir.

Hareket, kapılar, zar, gizli geçitler ve figürlerin odalar arasında taşınması bilinçli olarak modellenmez: her oda her tur seçilebildiği için çıkarım oyununa etkileri yoktur. Özel yetenek kartları gibi farklı baskılara ait ek kurallar kullanılmaz.

## Ajan nasıl düşünüyor?

1. **Kesin mantık:** Her kartın olası sahipleri tutulur. Kendi eli, el büyüklükleri, her kategoriden bir zarf kartı, cevap verememeler ve gösterilen kartlar kısıt oluşturur. Başkasına verilen gizli cevap, “bu üç karttan en az biri cevap verende” olarak kaydedilir. Yanlış suçlama da elenen bir zarf kombinasyonu olarak kullanılır.
2. **Olası dağılımlar:** Üç kişilik oyunda kendi eline uyan **bütün** dağılımlar (en fazla 115.500) eksiksiz sayılır ve geçmişle elenir. Zarfın mantıksal kısıtlara göre marjinal olasılıkları bu durumda tamdır. 4–6 kişide kısıtlara uyan tam kart dağılımları MCMC ile örneklenir. Kartların birbirinden bağımsız olduğu varsayılmaz; el büyüklükleri ve ortak sahiplik kısıtları korunur.
3. **Soru değerlendirme:** 324 karakter × silah × oda kombinasyonunun her biri, olası ilk cevaplayanlar ve gösterilecek kartlar üzerinden değerlendirilir. Beklenen zarf entropisi azalması, cevapsız kalma olasılığı, tekrar gösterilecek kartlar, kendi kartları ve geçmiş soru tekrarları özelliklere dönüşür.
4. **PPO:** Ajan bu özellikleri ve özel bilgi durumunu kullanarak soru seçer. Başlangıçta bilgi kazancını tercih eden politika, öğrenilmiş doğrusal ve sinir ağı düzeltmeleriyle güncellenir. Gerçek oyunlarda kazanma/kaybetme ödülü ve potansiyel farkına dayalı bilgi ödülü kullanılır. Rakipler rastgele, mantıksal, bilgi kazancı ve her rollout boyunca dondurulmuş kendi kopyası karışımıdır.
5. **Güvenli suçlama:** Örneklerde bir çözümün %100 görünmesi yeterli sayılmaz. Üç kişide kalan bütün dağılımların aynı zarfı vermesi gerekir. 4–6 kişide kısıt çözücüsü her alternatif karakter/silah/oda için geçerli bir dağılım bulunamayacağını kanıtlamadan otomatik suçlama yapılmaz. Arama bütçesi dolarsa ajan soru sormaya devam eder. Doğrulanmış çözüm bulunduğunda suçlama zorlanır; bu nedenle RL'nin öğrendiği asıl karar hangi sorunun sorulacağıdır.

Bilgi kazancı bütün oyuncu sayılarında sonlu dağılım örnekleriyle **yaklaşık** hesaplanır. 4–6 kişide zarf olasılıkları da MCMC yaklaşımıdır; sınırlı örnek sayısı ve karışma süresi yanlılık yaratabilir. Üç kişide zarf olasılıkları mantıksal kanıta uyan dağılımların eşit ağırlıklı sayımından gelir; rakiplerin soru seçimini bir davranışsal olasılık modeli olarak kullanmaz. Kart gösterme davranışının dağılımları farklı ağırlıklandırması da bu sayımda modellenmez. Soru puanlaması ise varsayılan tekrar gösterme savunmasını modeller. İnsan farklı kartlar gösterdiğinde kesin mantık geçerliliğini korur. Bu çalışma matematiksel olarak optimal veya dünyadaki en güçlü ajan iddiası taşımaz. Eğitimden sonra ayrı tohumlarla ölçmek gerekir; birkaç yüz oyunluk hazır model bir başlangıçtır.

## Eğitim

```powershell
python -m cluedo_rl train --episodes 5000 --players 3 --particles 128 --sweeps 96 --output runs/strong
python -m cluedo_rl train --resume runs/strong/latest.pt --episodes 5000 --output runs/strong
```

`--episodes`, devam eğitiminde **eklenecek** oyun sayısıdır. `latest.pt` model ve optimizer durumunu, `metrics.jsonl` eğitim metriklerini, `config.json` son çalıştırmanın ayarlarını tutar. Checkpoint her rollout sonunda atomik olarak yazılır. `--seed` tam bir çalıştırmanın yeniden üretilebilirliğini sağlar; devam eğitimi rastgele sayı üreteçlerinin tüm iç durumlarını geri yüklemez, dolayısıyla kesintisiz eğitimle birebir aynı olmaz. CPU üzerinde PyTorch bir iş parçacığı kullanır; bu küçük ağ için fazla iş parçacığı çoğu zaman yavaştır.

Ödül: kazanma `+1`, başka bir oyuncunun kazanması/yanlış suçlama `-1`, beraberlik `-0.25`, devam eden karar `-0.005`. Ek şekillendirme `0.2 * (gamma * Phi(next) - Phi(now))`; `Phi = -H(zarf) / ln(324)` ve terminal durumda `Phi = 0`. GAE, PPO clipping, entropi düzenlemesi, gradyan kırpma ve yaklaşık KL ile erken durdurma uygulanır. İndirim, öğrenen oyuncunun kararları üzerinden hesaplanır; rakiplerin aradaki turları ortamın parçasıdır.

Daha çok oyuncu ve daha çok örnek hesaplama maliyetini artırır. 6 kişilik bir ajan için `--players 6` ile ayrıca eğitim/değerlendirme yapın. Özellik boyutları 3–6 kişide aynıdır, fakat bir oyuncu sayısında eğitim diğerlerinde güçlü performansı garanti etmez.

## Adil değerlendirme

```powershell
python -m cluedo_rl evaluate --checkpoint models/cluedo_ppo.pt --games 100 --output runs/rl_eval.json
python -m cluedo_rl evaluate --subject info --games 100 --output runs/info_eval.json
python -m cluedo_rl evaluate --subject logical --games 100 --output runs/logical_eval.json
```

Her rakip tipi için ayrı ayrı `--games` oyun oynanır. Öğrenen koltuğu ve başlangıç koltuğu döndürülür. Varsayılan değerlendirme tohumları eğitimden ayrıdır. Aynı `--seed`, `--games`, `--players`, `--particles` ve `--sweeps` ile karşılaştırın. Rapor kazanma oranı, Wilson %95 güven aralığı, beraberlik, yanlış suçlama sayısı, koltuklara göre galibiyet ve tur sayılarını içerir. Politika kararları farklı olduğundan rastgelelik akışları zamanla farklılaşabilir; bu tam eşleşmiş rastgelelik deneyi değildir.

Rakipler de aynı mantık motorunu ve güvenli suçlamayı kullanır. Böylece rastgele rakip, zarfı öğrense bile hiç suçlamayan yapay derecede zayıf bir rakip değildir. `info` her adımda en yüksek yaklaşık bilgi kazancını seçen güçlü açgözlü karşılaştırmadır. PPO'nun onu geçtiğini ölçüm yapmadan varsaymayın. Küçük örnekli sonuçlar için [BENCHMARK.md](BENCHMARK.md) dosyasına bakın.

## Kod arayüzü

```python
from cluedo_rl import Game
from cluedo_rl.agents import BeliefAgent

game = Game(n_players=4, seed=17)
agents = [BeliefAgent(seed=p, particles=128) for p in range(4)]
while not game.done:
    p = game.current
    agent = agents[p]
    action = agent.act(game.view(p))
    game.step(action, accuse_after=agent.after_suggestion)
print(game.winner)
```

Aynı erişim kuralı Python ajan API'sinde de bulunur. Kart kimliklerinde odalar `12..20`, arayüzdeki oda numaraları `1..9`'dur:

```python
# Arayüzde oda 1, 2, 3: karakter ve silahı da ajan birlikte seçer.
action = agent.act(game.view(p), allowed_rooms=[12, 13, 14])
# Arayüzde oda 4 ve 5 yasak; diğerleri kullanılabilir.
action = agent.act(game.view(p), blocked_rooms=[15, 16])
```

İki liste birlikte verilirse yasaklar önceliklidir. Aynı argümanlar PPO, bilgi kazancı, mantıksal ve rastgele ajanlarda desteklenir. Hiçbir yasal soru ve doğrulanmış suçlama yoksa `NoLegalAction` oluşur. Model mimarisi ve eğitim varsayılanları değişmemiştir; kısıtsız eski ölçümler hareket kısıtlı oyunların performans ölçümü değildir.

`Game` hakemdir ve tüm gizli durumu bilir. Ajanlara sadece değişmez `View` verilir; burada başkalarının elleri veya zarf bulunmaz. `step()` dönüşü ve `game.envelope` hakemin erişimidir; bunları doğrudan ajan girdisi yapmayın. `reveal` callback'i yalnızca cevaplayanın görünümünü ve yasal gösterim seçeneklerini alır. `accuse_after` callback'i soran kişinin güncel görünümünü alır, üç kart veya `None` döndürür. Bir soru ile ardından gelen suçlama aynı tur numarasına sahip iki olay oluşturabilir.

Dosyalar: `game.py` kurallar, `belief.py` çıkarım/örnekleme, `agents.py` soru özellikleri ve rakipler, `policy.py` ağ, `training.py` PPO, `evaluation.py` ölçüm, `cli.py` terminal arayüzü. Gymnasium bağımlılığı gerekmez; eğitim, rakip turlarını yürüten doğrudan Python ortamını kullanır.

## Eşleştirilmiş politika karşılaştırması (Phase 02)

Yeni değerlendirme modülü mevcut PPO'yu, aynı mimarinin eğitilmemiş halini ve
bilgi kazancı ajanını ortak başlangıç koşullarıyla karşılaştırır. Eğitim yapmaz.
Eğitilmemiş ağın bilgi kazancı önceliği korunur; bu bir rastgele ajan değildir.

```powershell
python -B -m cluedo_rl.paired_evaluation --output reports/my_phase02_pilot.json
```

Varsayılan pilot: 3/4/6 oyuncu, bilgi kazancı rakipleri, tüm odalar veya tur başına
3 erişilebilir oda, her koşulda 1 eşleştirilmiş oyun; üç politika için toplam
18 oyun. `--games` her oyuncu/rakip/oda koşulundaki seed sayısıdır. Pilot koltuk
dengelemeye veya üstünlük sonucu çıkarmaya yetmez. Her oyuncu sayısını ayrı
değerlendirin; 3 oyuncuda exact, diğerlerinde MCMC kullanılır.

JSON raporunda oyun/karar kayıtları, koltuk dağılımları, eşleştirilmiş galibiyet
farkları, soru sonrası entropi değişimi (nat), kişisel tur sayısı, karar ve
callback süreleri, model/kaynak SHA-256 değerleri bulunur. MCMC entropi değişimi
yaklaşıktır ve negatif olabilir. Kazanmak için gereken kişisel tur ortalaması
yalnız kazanılan oyunları kapsar. Mevcut çıktı dosyaları üzerine yazılmaz;
tekrarlamak için yeni bir çıktı adı seçin.

Daha geniş bir deneyde `--games` değerini oyuncu sayısının katı seçmek koltukları;
oyuncu sayısının karesinin katı seçmek koltuk/başlangıç kombinasyonlarını dengeler.
`--players`, `--opponents`, `--scenarios`, `--particles`, `--sweeps`, `--max-turns`,
`--seed` ve `--baseline-seed` seçenekleri için `--help` kullanın. Geniş deneyler
pilot sonrasında ayrıca planlanmalıdır. Eski `evaluate` komutu değişmemiştir.
