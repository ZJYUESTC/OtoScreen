"""Canonical model-label and Chinese query mappings for local retrieval."""

from __future__ import annotations

from typing import Final


MODEL_LABEL_TO_TOPIC: Final[dict[str, str]] = {
    "normal": "Normal tympanic membrane",
    "secretory_otitis_media": "Secretory otitis media",
    "acute_otitis_media": "Acute otitis media",
    "chronic_otitis_media": "Chronic otitis media",
    "poor_ventilation": "Poor ventilation",
    "bullous_myringitis": "Bullous myringitis",
    "tympanic_perforation": "Tympanic membrane perforation",
    "tympanic_tube": "Tympanic tube",
    "tympanosclerosis": "Tympanosclerosis",
    "ear_canal_cerumen": "Cerumen impaction",
    "adhesive_otitis_media": "Adhesive otitis media",
    "cholesteatoma": "Cholesteatoma",
    "fungal_otitis_externa": "Fungal otitis externa",
    "tympanic_hemotympanum": "Hemotympanum",
    "ear_canal_foreign_body": "Foreign body in ear canal",
}

# Unicode escapes keep the source portable across Windows console encodings while
# preserving Chinese labels passed by HarmonyOS or web clients.
CHINESE_LABEL_TO_TOPIC: Final[dict[str, str]] = {
    "\u6b63\u5e38": "Normal tympanic membrane",
    "\u6b63\u5e38\u9f13\u819c": "Normal tympanic membrane",
    "\u5206\u6ccc\u6027\u4e2d\u8033\u708e": "Secretory otitis media",
    "\u6025\u6027\u4e2d\u8033\u708e": "Acute otitis media",
    "\u6162\u6027\u4e2d\u8033\u708e": "Chronic otitis media",
    "\u9f13\u5ba4\u901a\u6c14\u4e0d\u826f": "Poor ventilation",
    "\u901a\u6c14\u4e0d\u826f": "Poor ventilation",
    "\u5927\u75b1\u6027\u9f13\u819c\u708e": "Bullous myringitis",
    "\u9f13\u819c\u7a7f\u5b54": "Tympanic membrane perforation",
    "\u9f13\u819c\u7f6e\u7ba1": "Tympanic tube",
    "\u9f13\u5ba4\u786c\u5316": "Tympanosclerosis",
    "\u8033\u9053\u8033\u57a2": "Cerumen impaction",
    "\u8033\u57a2\u6813\u585e": "Cerumen impaction",
    "\u7c98\u8fde\u6027\u4e2d\u8033\u708e": "Adhesive otitis media",
    "\u80c6\u8102\u7624": "Cholesteatoma",
    "\u771f\u83cc\u6027\u5916\u8033\u9053\u708e": "Fungal otitis externa",
    "\u9f13\u5ba4\u79ef\u8840": "Hemotympanum",
    "\u8033\u9053\u5f02\u7269": "Foreign body in ear canal",
}

CHINESE_QUERY_EXPANSIONS: Final[dict[str, str]] = {
    "\u5149\u9525": "cone of light",
    "\u9524\u9aa8\u67c4": "handle of malleus",
    "\u9524\u9aa8\u77ed\u7a81": "short process of malleus",
    "\u9524\u9aa8": "malleus",
    "\u8110\u90e8": "umbo",
    "\u677e\u5f1b\u90e8": "pars flaccida",
    "\u7d27\u5f20\u90e8": "pars tensa",
    "\u8033\u57a2": "cerumen",
    "\u8033\u5c4e": "cerumen",
    "\u9f13\u819c": "tympanic membrane",
    "\u7a7f\u5b54": "perforation",
    "\u624b\u672f": "surgery",
    "\u6297\u751f\u7d20": "antibiotic",
    "\u590d\u67e5": "follow up",
    "\u8033\u75db": "ear pain",
    "\u6d41\u8103": "discharge",
    "\u542c\u529b\u4e0b\u964d": "hearing loss",
    "\u7729\u6655": "vertigo",
    "\u8033\u9e23": "tinnitus",
    "\u611f\u67d3": "infection",
    "\u53d1\u708e": "inflammation",
    "\u80c6\u8102\u7624": "cholesteatoma",
    "\u4e2d\u8033\u708e": "otitis media",
    "\u5916\u8033\u9053\u5f02\u7269": "foreign body",
    "\u53d1\u70ed": "fever",
}


def resolve_topic(value: str) -> str | None:
    """Resolve a model label, Chinese label, or canonical English topic."""
    clean = value.strip()
    if not clean:
        return None
    if clean in MODEL_LABEL_TO_TOPIC:
        return MODEL_LABEL_TO_TOPIC[clean]
    if clean in CHINESE_LABEL_TO_TOPIC:
        return CHINESE_LABEL_TO_TOPIC[clean]

    lower = clean.lower()
    for topic in MODEL_LABEL_TO_TOPIC.values():
        if topic.lower() == lower:
            return topic
    for chinese_label, topic in CHINESE_LABEL_TO_TOPIC.items():
        if chinese_label in clean:
            return topic
    return None


def display_topic(value: str) -> str:
    """Return a canonical topic where possible, otherwise retain caller input."""
    return resolve_topic(value) or value.strip() or "Unknown topic"
