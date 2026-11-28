# Ölçülmüş sonuçlar

Bu sonuçlar küçük bir başlangıç deneyidir; optimal politika veya istatistiksel üstünlük kanıtı değildir.

Oyuncu sayısı: 3; test tohumu: 100000; dağılım örneği: 64; tur sınırı: 100.
Her satır, aynı türden iki rakibe karşı oynayan bir ajanı ölçer. Koltuklar döndürülür. Üç kişilik bütün olası dağılımlar mantıksal olarak takip edilir; soru puanları sonlu örneklerden hesaplanır.

| Ajan | Rakipler | Galibiyet | Kazanma | %95 güven aralığı | Ortalama tur | Yanlış suçlama |
|---|---|---:|---:|---:|---:|---:|
| PPO | random | 21/24 | %87.5 | %69.0–95.7 | 16.0 | 0 |
| PPO | logical | 8/24 | %33.3 | %18.0–53.3 | 14.2 | 0 |
| PPO | info | 8/24 | %33.3 | %18.0–53.3 | 11.8 | 0 |
| Bilgi kazancı | random | 21/24 | %87.5 | %69.0–95.7 | 16.5 | 0 |
| Bilgi kazancı | logical | 11/24 | %45.8 | %27.9–64.9 | 14.3 | 0 |
| Bilgi kazancı | info | 7/24 | %29.2 | %14.9–49.2 | 12.0 | 0 |

Üç eşit oyuncuda doğal referans kazanma oranı yaklaşık %33'tür. Aynı güçlü rakiplerle oynamak, rastgele rakiplerle oynamaktan farklı bir ölçüttür. Yanlış suçlamanın sıfır olması mantıksal güvenlik katmanının sonucudur; PPO'nun tek başına öğrendiği bir başarı değildir.

Güven aralıkları Wilson yöntemiyledir. 24 oyunluk hücreler geniş belirsizlik taşır. Politika kararları rastgelelik akışını değiştirdiği için aynı başlangıç tohumları bütünüyle eşleşmiş karşılaştırma oluşturmaz. Eğitimdeki kazanma oranları bu tabloya dahil edilmez.

Model ve doğrulama seçimi: [model kartı](models/model_card.json). Ham ölçümler: [PPO](reports/final_rl.json), [bilgi kazancı](reports/final_info.json).

Yeniden üretmek için:

```powershell
python -m cluedo_rl evaluate --checkpoint models/cluedo_ppo.pt --games 24 --particles 64 --sweeps 32 --max-turns 100 --output reports/final_rl.json
python -m cluedo_rl evaluate --subject info --games 24 --particles 64 --sweeps 32 --max-turns 100 --output reports/final_info.json
python scripts/report.py
```
