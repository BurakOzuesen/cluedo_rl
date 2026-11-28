"""Generate the checked-in benchmark table from evaluation JSON, no ML imports."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl", default="reports/final_rl.json")
    parser.add_argument("--baseline", default="reports/final_info.json")
    parser.add_argument("--output", default="BENCHMARK.md")
    args = parser.parse_args()
    rl, baseline = [json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.rl, args.baseline)]
    keys = ("seed", "players", "particles", "sweeps", "max_turns")
    if any(rl[k] != baseline[k] for k in keys):
        raise ValueError("Evaluation settings do not match")
    lines = ["# Ölçülmüş sonuçlar", "", "Bu sonuçlar küçük bir başlangıç deneyidir; optimal politika veya istatistiksel üstünlük kanıtı değildir.", "",
             f"Oyuncu sayısı: {rl['players']}; test tohumu: {rl['seed']}; dağılım örneği: {rl['particles']}; tur sınırı: {rl['max_turns']}.",
             "Her satır, aynı türden iki rakibe karşı oynayan bir ajanı ölçer. Koltuklar döndürülür. Üç kişilik bütün olası dağılımlar mantıksal olarak takip edilir; soru puanları sonlu örneklerden hesaplanır.", "",
             "| Ajan | Rakipler | Galibiyet | Kazanma | %95 güven aralığı | Ortalama tur | Yanlış suçlama |", "|---|---|---:|---:|---:|---:|---:|"]
    for data, label in ((rl, "PPO"), (baseline, "Bilgi kazancı")):
        for r in data["reports"]:
            low, high = r["win_rate_95ci"]
            lines.append(f"| {label} | {r['opponent']} | {r['wins']}/{r['games']} | %{100*r['win_rate']:.1f} | %{100*low:.1f}–{100*high:.1f} | {r['mean_turns']:.1f} | {r['wrong_accusations']} |")
    lines += ["", "Üç eşit oyuncuda doğal referans kazanma oranı yaklaşık %33'tür. Aynı güçlü rakiplerle oynamak, rastgele rakiplerle oynamaktan farklı bir ölçüttür. Yanlış suçlamanın sıfır olması mantıksal güvenlik katmanının sonucudur; PPO'nun tek başına öğrendiği bir başarı değildir.", "",
              "Güven aralıkları Wilson yöntemiyledir. 24 oyunluk hücreler geniş belirsizlik taşır. Politika kararları rastgelelik akışını değiştirdiği için aynı başlangıç tohumları bütünüyle eşleşmiş karşılaştırma oluşturmaz. Eğitimdeki kazanma oranları bu tabloya dahil edilmez.", "",
              "Model ve doğrulama seçimi: [model kartı](models/model_card.json). Ham ölçümler: [PPO](reports/final_rl.json), [bilgi kazancı](reports/final_info.json).", "",
              "Yeniden üretmek için:", "", "```powershell",
              "python -m cluedo_rl evaluate --checkpoint models/cluedo_ppo.pt --games 24 --particles 64 --sweeps 32 --max-turns 100 --output reports/final_rl.json",
              "python -m cluedo_rl evaluate --subject info --games 24 --particles 64 --sweeps 32 --max-turns 100 --output reports/final_info.json",
              "python scripts/report.py", "```", ""]
    Path(args.output).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
