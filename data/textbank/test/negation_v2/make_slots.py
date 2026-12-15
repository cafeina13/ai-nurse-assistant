"""Deterministic slots for the negation test set: anchor topic x group, split over two writers."""
import json, itertools, sys
anchors = [
 ("breathing","critical","cannot_breathe"),("breathing","critical","choking"),
 ("breathing","critical","short_of_breath"),("breathing","critical","oxygen_not_reaching"),
 ("breathing","soon","short_of_breath"),("breathing","soon","wheezing"),("breathing","soon","oxygen_not_reaching"),
 ("pain","critical","chest_pain"),("pain","critical","sudden_severe_headache"),
 ("pain","soon","new_pain"),("pain","soon","worsening_pain"),
 ("neuro","critical","unresponsive"),("neuro","critical","speech_face_change"),
 ("neuro","critical","confusion"),("neuro","critical","dizzy_faint"),
 ("neuro","soon","confusion"),("neuro","soon","dizzy_faint"),
 ("other_symptom","critical","chills_with_confusion"),
 ("other_symptom","soon","nausea_vomiting"),("other_symptom","soon","fever_chills"),("other_symptom","soon","diarrhea"),
 ("fall_injury","critical","fell"),("fall_injury","critical","heavy_bleeding"),("fall_injury","critical","vomiting_blood"),
 ("fall_injury","soon","minor_bleeding"),
 ("medication","critical","side_effect"),("medication","soon","side_effect"),
 ("emotional","critical","hopelessness"),("emotional","soon","anxiety_fear"),
]
speakers = ["patient","companion"]
tones = ["calm","neutral","urgent"]
spellings = ["standard","ascii","casual"]
slots = {"S": [], "H": []}
i = 5  # shifted from the first set so speaker, tone and spelling combine differently
for a_i, (cat, urg, topic) in enumerate(anchors):
    for w in ("S", "H"):
        for g in range(2):
            slots[w].append({"group": f"{w}{a_i:02d}{g}", "category": cat, "urgency": urg, "topic": topic,
                             "speaker": speakers[i % 2], "tone": tones[i % 3], "spelling": spellings[(i // 3) % 3]})
            i += 1
out = sys.argv[1]
for w, s in slots.items():
    json.dump(s, open(f"{out}/slots_{w}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(w, len(s))
