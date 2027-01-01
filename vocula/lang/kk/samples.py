"""Sample sentences in Kazakh: for speed measurements, warm-up and export checks."""

from __future__ import annotations

# What each place means: Language.samples (vocula/lang/base.py)
SAMPLES: tuple[str, ...] = (
    "Иә.",
    "Қайырлы күн!",
    "Пойыз үшінші жолдан он бес минуттан кейін жүреді.",
    "Біз базардан 15 килограмм алма және 3 банка бал сатып алдық.",
    "Жазда қайда баратыныңызды шештіңіз бе?",
    "Бүгін ауа райы жылы, сондықтан балалар аулада ойнап жүр.",
    (
        "Қараңғы түскенде біз өзен жағасына от жағып, балық сорпасын пісірдік те, судың сарылын "
        "ұзақ тыңдадық, ал таңертең заттарымызды жинап, әрі қарай жолға шықтық."
    ),
)

# Stress-marked phrases of the frontend fingerprint. The list is frozen: editing it changes the
# token contract, i.e. makes all checkpoints incompatible (Language.probe).
PROBE: tuple[str, ...] = (
    "Сәл+ем, қал+ың қал+ай? Бүг+ін ауа рай+ы жақс+ы.",
    "Мен интернетте от+ырмын, а т+ы?",  # hybrid: Russian stem + Kazakh suffix
    "Конф+етк+е тойғызуд+ың өзін+ің.",
    "Сен қайд+а бар+асың? Қаз+ір үйг+е қайт+амын.",
)
