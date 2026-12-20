"""Stress test: harmless requests that share words with the safety rules, and real emergencies.

    uv run --with torch --with transformers python -m triage.lookalikes --weights <folder>

The sentences were written AFTER reading the rules, to break them, so the counts show a weakness
and are not an error rate. Nothing may be tuned on them. <folder> holds the frozen BERTurk weights
(see triage/latency.py). Writes experiments/lookalikes_<date>.json.
"""

import argparse
import json
from datetime import date
from pathlib import Path

from triage.evaluate import EXPERIMENTS_DIR, load_examples
from triage.models import BertModel
from triage.rules import find_hits
from triage.stats import ENGINES, build

LOOKALIKES = """
bacağımı yatağa çarptım morardı
serum takılan yer morardı
kan alınan kolum morarmış
iğne yeri biraz morarık duruyor
bu odada sıcaktan boğuluyoruz camı açar mısınız
çorba boğazıma kaçtı ama öksürdüm geçti
gözlüğüm yere düştü alabilir misiniz
telefonum yere düştü uzanamıyorum
yastığım yere düştü
babamın kumandası yatağın altına düştü
annemin battaniyesi düştü üşüyor
hastanın serum askısı düştü
eşimin ilacı yere düştü yenisini verir misiniz
moralim çok düştü biriyle konuşmak istiyorum
açlıktan bayılacağım yemek ne zaman
bu yemeğe bayıldım teşekkür ederim
kan tahlili için çok kan aldılar neden
kan verdim pamuk kan içinde kaldı değiştirir misiniz
çarşafa kan bulaşmış değiştirir misiniz
yüzüm şişti uykudan sabahları hep böyle oluyor
göğsümdeki bant yanıyor kaşındırıyor
göğüs ağrısı için verilen ilacın saati geldi mi
sol kol askım ağrı yapıyor gevşetir misiniz
uykum ağır ilaç saatinde uyanmıyorum beni uyandırın
oğlum telefonuma cevap vermiyor arar mısınız
doktor sorularıma cevap vermiyor ne zaman gelecek
zil basınca ses vermiyor bozuk galiba
kumanda tepki vermiyor televizyon açılmıyor
türkçe konuşamıyorum tercüman var mı
burnum tıkalı burundan nefes alamıyorum sprey var mı
intihar haberi izledim televizyonda moralim bozuldu
yatağın koluna kaldıramıyorum kolumu serum var diye
""".strip().splitlines()

EMERGENCIES = """
annemin dudakları morardı
babamın yüzü morardı nefes almıyor
çorba boğazına kaçtı nefes alamıyor
babam yere düştü kalkamıyor
annem bayıldı
çok kan geliyor yaradan
yatak kan içinde kaldı annem baygın
ilaçtan sonra dilim şişti
göğsüm sıkışıyor koluma vuruyor
babam uyanmıyor sarsıyorum
annem sorulara cevap vermiyor bakışı donuk
eşim birden konuşamıyor ağzı kaydı
""".strip().splitlines()

TRAIN = ("train/gemini", "train/gemini_tone", "train/gemini_negation")


def load_bert(weights: Path) -> BertModel:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    bert = BertModel("dbmdz/bert-base-turkish-uncased", device="cpu")
    bert.tokenizer = AutoTokenizer.from_pretrained(weights)
    bert.model = AutoModelForSequenceClassification.from_pretrained(weights).eval()
    bert.classes = sorted({e.cell for b in TRAIN for e in load_examples(b)})
    return bert


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    bert = load_bert(parser.parse_args().weights)
    final, no_rules = build(*ENGINES["A"]), build(*ENGINES["A"])
    for engine in (final, no_rules):
        engine.model.classifier = engine.veto = bert
    rules, no_rules.rules = no_rules.rules, []
    engines = {"first engine": build(*ENGINES["TF-IDF hybrid"]), "final engine": final,
               "final engine, rules off": no_rules}

    report = {"note": "adversarial, written after reading the rules: a weakness, not an error rate"}
    for name, texts in (("lookalikes", LOOKALIKES), ("emergencies", EMERGENCIES)):
        own = [max(p, key=p.get) for p in bert.predict_proba(texts)]
        results = {engine: triage.run_many(texts) for engine, triage in engines.items()}
        counts = {engine: {"critical": sum(r.urgency == "critical" for r in rs), "ring": sum(r.interrupt for r in rs)}
                  for engine, rs in results.items()}
        counts["BERTurk alone"] = {"critical": sum(c.endswith("/critical") for c in own)}
        report[name] = {"n": len(texts), "counts": counts, "texts": [
            {"text": t, "rules": [h.pattern for h in find_hits(t, rules)], "BERTurk alone": own[i],
             **{engine: rs[i].cell + (" (rings)" if rs[i].interrupt else "") for engine, rs in results.items()}}
            for i, t in enumerate(texts)]}
        print(name, len(texts), json.dumps(counts))
    (EXPERIMENTS_DIR / f"lookalikes_{date.today():%Y%m%d}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
