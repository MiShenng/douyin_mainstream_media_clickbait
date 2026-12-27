"""Nine independently coded indicators. All matching rules are local and editable."""
from pathlib import Path
import json
import re
import unicodedata

FEATURES = ("ellipsis", "question", "pronoun", "appeal", "hyperbole",
            "exclamation", "slang", "listicle", "formulaic")
PUNCT = {"ellipsis", "question", "exclamation"}
DEFAULT = Path(__file__).with_name("rules.json")


def normalize(text):
    return unicodedata.normalize("NFKC", text)


class Detector:
    def __init__(self, path=DEFAULT):
        self.spec = json.loads(Path(path).read_text(encoding="utf-8"))
        spec = self.spec["features"]
        if set(spec) != set(FEATURES):
            raise ValueError("规则文件应包含原定的九个特征键")
        self.labels = []
        self.rules = {}
        for name in FEATURES:
            group = spec[name]
            self.labels.append(group["label"])
            terms = sorted({normalize(s) for s in group.get("terms", [])}, key=lambda s: (-len(s), s))
            parts = [re.escape(s) for s in terms] + group.get("patterns", [])
            if not parts or "" in terms:
                raise ValueError(f"{name} 规则为空")
            rule = re.compile("|".join(f"(?:{s})" for s in parts))
            if rule.search(""):
                raise ValueError(f"{name} 规则会命中空字符串")
            self.rules[name] = rule

    def detect(self, text):
        text = normalize(text)
        hits = {}
        for name, regex in self.rules.items():
            evidence = list(dict.fromkeys(m.group() for m in regex.finditer(text) if m.group()))
            if evidence:
                hits[name] = evidence
        flags = {name: int(name in hits) for name in FEATURES}
        return dict(**flags, clickbait=int(bool(hits)), strict=int(bool(hits.keys() - PUNCT)),
                    evidence=json.dumps(hits, ensure_ascii=False, separators=(",", ":")))
