"""Lexical data of the normalizer: units, months, endings, abbreviations, symbols."""

from __future__ import annotations

import re

from ..inventory import PUNCTUATION
from .clean import RU_LETTER, RU_VOWELS

# Regex character classes: Russian letters only.
UPPER = "А-ЯЁ"
LETTER = RU_LETTER
VOWELS = RU_VOWELS
PUNCTUATION_CLASS = "".join(re.escape(mark) for mark in PUNCTUATION)
NUMBER = r"\d+(?:,\d+)?"  # integer or decimal with a comma

PROVIDERS: tuple[str, ...] = ("none", "rules")


def _split(spec: str) -> list[str]:
    """Words separated by spaces and newlines."""
    return spec.split()


def _government(spec: str) -> dict[str, tuple[str, ...]]:
    """Lines ``cases: prepositions`` → ``{preposition: cases}``; the first case is the main one."""
    table: dict[str, tuple[str, ...]] = {}
    for line in spec.strip().splitlines():
        cases, _, words = line.partition(":")
        for word in words.split():
            table[word] = tuple(cases.split())
    return table


# Cases governed by a preposition (or a comparative) before a number.
PREPOSITIONS: dict[str, tuple[str, ...]] = _government(
    """
    gen: без безо до из изо от ото у около после для кроме вокруг против среди вместо вне мимо
    gen: возле свыше более менее больше меньше порядка ради из-за из-под накануне посреди вдоль
    gen: внутри сверх напротив старше младше моложе выше ниже дороже дешевле раньше позже позднее
    acc prep: в во на
    acc ins: за под подо
    acc: про через сквозь
    prep: о об обо при
    dat: к ко благодаря согласно вопреки навстречу
    gen ins: с со
    ins: между над надо перед передо
    dat acc prep: по
    """
)
# Overrides for places («в городе», «по улице»), years and centuries («в 1999 году»,
# «на 2026 год») and dates («на 5 мая» — accusative).
LOCATIVE_PREPOSITIONS = _government("prep: в во на\ndat: по\nins: за под")
YEAR_PREPOSITIONS = _government("prep: в во\nacc: по на за")
DATE_PREPOSITIONS = _government("acc: в во по на за")

# --- units and currencies --------------------------------------------------------------------

# (lemma, tail after the noun, symbols)
_UNIT_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("километр", "в час", ("км/ч",)),
    ("миля", "в час", ("миль/ч",)),
    ("метр", "в секунду", ("м/с",)),
    ("мегабит", "в секунду", ("Мбит/с",)),
    ("гигабит", "в секунду", ("Гбит/с",)),
    ("килобит", "в секунду", ("Кбит/с", "кбит/с")),
    ("оборот", "в минуту", ("об/мин",)),
    ("удар", "в минуту", ("уд/мин",)),
    ("градус", "Цельсия", ("°C", "°С")),
    ("градус", "Фаренгейта", ("°F",)),
    ("градус", "", ("°",)),
    ("процент", "", ("%",)),
    ("квадратный километр", "", ("км²", "кв. км", "кв.км")),
    ("квадратный метр", "", ("м²", "кв. м", "кв.м")),
    ("квадратный сантиметр", "", ("см²", "кв. см", "кв.см")),
    ("квадратный миллиметр", "", ("мм²",)),
    ("кубический метр", "", ("м³", "куб. м", "куб.м")),
    ("кубический сантиметр", "", ("см³", "куб. см", "куб.см")),
    ("кубический километр", "", ("км³",)),
    ("километр", "", ("км", "km")),
    ("метр", "", ("м",)),
    ("сантиметр", "", ("см", "cm")),
    ("миллиметр", "", ("мм", "mm")),
    ("килограмм", "", ("кг", "kg")),
    ("грамм", "", ("г",)),
    ("миллиграмм", "", ("мг",)),
    ("микрограмм", "", ("мкг",)),
    ("микрометр", "", ("мкм",)),
    ("нанометр", "", ("нм",)),
    ("тонна", "", ("т",)),
    ("литр", "", ("л",)),
    ("миллилитр", "", ("мл",)),
    ("гектар", "", ("га",)),
    ("час", "", ("ч",)),
    ("минута", "", ("мин",)),
    ("секунда", "", ("с", "сек")),
    ("миллисекунда", "", ("мс", "ms")),
    ("сутки", "", ("сут",)),
    ("неделя", "", ("нед",)),
    ("месяц", "", ("мес",)),
    ("день", "", ("дн",)),
    ("штука", "", ("шт",)),
    ("человек", "", ("чел",)),
    ("гигабайт", "", ("ГБ", "Гб", "GB")),
    ("мегабайт", "", ("МБ", "Мб", "MB")),
    ("килобайт", "", ("КБ", "Кб", "KB")),
    ("терабайт", "", ("ТБ", "Тб", "TB")),
    ("киловатт-час", "", ("кВт·ч", "кВт⋅ч", "кВт*ч", "кВтч")),
    ("миллиампер-час", "", ("мА·ч", "мА⋅ч", "мА*ч", "мАч")),
    ("гигаватт", "", ("ГВт",)),
    ("мегаватт", "", ("МВт",)),
    ("киловатт", "", ("кВт",)),
    ("лошадиная сила", "", ("л.с",)),
    ("килокалория", "", ("ккал",)),
    ("килоджоуль", "", ("кДж",)),
    ("джоуль", "", ("Дж",)),
    ("мегапаскаль", "", ("МПа",)),
    ("килопаскаль", "", ("кПа",)),
    ("промилле", "", ("‰",)),
    ("экземпляр", "", ("экз",)),
    ("единица", "", ("ед",)),
    ("ватт", "", ("Вт",)),
    ("вольт", "", ("В",)),
    ("герц", "", ("Гц", "Hz")),
    ("килогерц", "", ("кГц", "kHz")),
    ("мегагерц", "", ("МГц", "MHz")),
    ("гигагерц", "", ("ГГц", "GHz")),
    ("децибел", "", ("дБ",)),
    ("рубль", "", ("руб", "р", "₽", "RUB")),
    ("копейка", "", ("коп",)),
    ("доллар", "", ("$", "USD", "долл")),
    ("евро", "", ("€", "EUR")),
    ("фунт", "стерлингов", ("£", "GBP")),
    ("юань", "", ("¥", "CNY")),
    ("гривна", "", ("₴", "UAH")),
    ("тенге", "", ("₸", "KZT", "тг")),
    ("лира", "", ("₺", "TRY")),
    ("рупия", "", ("₹", "INR")),
    ("манат", "", ("₼", "AZN")),
)
# Compound "numerator/denominator" units not listed above: the denominator is time
# («км/с» → «километров в секунду», «руб/мес» → «рублей в месяц») or a measure («кг/м³» →
# «килограммов на кубический метр»; money takes «за»: «₸/м²» → «тенге за квадратный метр»).
# The denominator is accusative. «кВт/ч» is not generated: it is almost always kilowatt-hour.
_PER_TIME: dict[str, str] = {
    "с": "секунду", "сек": "секунду", "мин": "минуту", "ч": "час", "сут": "сутки",
    "нед": "неделю", "мес": "месяц", "год": "год",
}  # fmt: skip
_PER_MEASURE: dict[str, str] = {
    "м²": "квадратный метр", "кв. м": "квадратный метр", "кв.м": "квадратный метр",
    "м³": "кубический метр", "км": "километр", "м": "метр", "кг": "килограмм", "г": "грамм",
    "т": "тонну", "л": "литр", "шт": "штуку", "чел": "человека",
}  # fmt: skip
_RATE_UNITS: tuple[str, ...] = (
    "км", "м", "см", "мм", "кг", "г", "т", "л", "мл",
    "ГБ", "Гб", "МБ", "Мб", "КБ", "Кб", "ТБ", "Тб",
)  # fmt: skip
_DENSITY_UNITS: tuple[str, ...] = ("кг", "г", "мг", "т", "л", "мл")
_MONEY_UNITS: tuple[str, ...] = (
    "руб", "р", "₽", "коп", "$", "долл", "€", "£", "¥", "₴", "₸", "тг",
)  # fmt: skip
# there is no money per second, and «р/с» means a bank account
_MONEY_PER_TIME = {k: v for k, v in _PER_TIME.items() if k not in ("с", "сек", "мин")}


def _compound_units() -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    lemma_of = {short: (lemma, tail) for lemma, tail, shorts in _UNIT_GROUPS for short in shorts}
    groups: list[tuple[str, str, tuple[str, ...]]] = []
    plans = (
        (_RATE_UNITS, _PER_TIME, "в"),
        (_MONEY_UNITS, _MONEY_PER_TIME, "в"),
        (_DENSITY_UNITS, _PER_MEASURE, "на"),
        (_MONEY_UNITS, _PER_MEASURE, "за"),
    )
    for numerators, denominators, preposition in plans:
        for top in numerators:
            lemma, tail = lemma_of[top]
            for bottom, noun in denominators.items():
                if top == bottom or f"{top}/{bottom}" in lemma_of:
                    continue
                said = f"{tail} {preposition} {noun}".strip()
                groups.append((lemma, said, (f"{top}/{bottom}",)))
    return tuple(groups)


# symbol → (lemma, tail): «км/ч» → («километр», «в час»)
UNITS: dict[str, tuple[str, str]] = {
    short: (lemma, tail)
    for lemma, tail, shorts in _UNIT_GROUPS + _compound_units()
    for short in shorts
}
# Abbreviations whose trailing dot belongs to the abbreviation, not the end of the phrase
# (unless a new sentence starts next).
_DOTTED = frozenset(_split("руб р коп мин сек сут нед мес дн шт чел долл ч г т тг экз ед л.с"))
DOTTED: frozenset[str] = _DOTTED | {
    unit for unit in UNITS if "/" in unit and unit.rsplit("/", 1)[1] in _DOTTED
}
# One-letter units easily confused with a preposition or word: only before punctuation or
# at the end of text («5 с.», but not «5 с друзьями»).
BARE: frozenset[str] = frozenset(("с", "В"))
SCALES: dict[str, str] = {"тыс": "тысяча", "млн": "миллион", "млрд": "миллиард", "трлн": "триллион"}
# Subunit coins: «12,50 руб.» → «двенадцать рублей пятьдесят копеек».
CENTS: dict[str, str] = {
    "рубль": "копейка",
    "доллар": "цент",
    "евро": "цент",
    "гривна": "копейка",
    "фунт": "пенс",
    "тенге": "тиын",
}
# Unit abbreviations without a preceding number: «млн жителей» → «миллионов жителей».
STANDALONE: tuple[tuple[str, str], ...] = (
    ("тыс.", "тысяча"),
    ("млн", "миллион"),
    ("млрд", "миллиард"),
    ("трлн", "триллион"),
    ("руб.", "рубль"),
    ("коп.", "копейка"),
    ("км", "километр"),
    ("кг", "килограмм"),
)

# --- dates -----------------------------------------------------------------------------------

_MONTH_STEMS = _split("январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр")
# months in the genitive: «5 мая»
MONTHS: tuple[str, ...] = tuple(
    stem + ("а" if stem in ("март", "август") else "я") for stem in _MONTH_STEMS
)
# abbreviated months after a day: «5 янв.»
MONTH_SHORT: dict[str, str] = {
    "янв": "января", "фев": "февраля", "февр": "февраля", "мар": "марта", "апр": "апреля",
    "июн": "июня", "июл": "июля", "авг": "августа", "сен": "сентября", "сент": "сентября",
    "окт": "октября", "ноя": "ноября", "нояб": "ноября", "дек": "декабря",
}  # fmt: skip
# any form of a month name: «в мае 2026», «март 1990»
MONTH_ANY = (
    "(?:" + "|".join("ма[йяюе]" if stem == "ма" else stem for stem in _MONTH_STEMS) + ")[а-яё]*"
)
TODAY: frozenset[str] = frozenset(_split("сегодня завтра вчера послезавтра позавчера"))

# --- endings after a hyphen ----------------------------------------------------------------


def _readings(spec: str) -> dict[str, tuple[tuple[str, str], ...]]:
    """Lines ``endings = case:gender …`` → ``{ending: ((case, gender), …)}``.

    Gender ``pl`` means plural; "*" — animate only (acc. = gen.).
    """
    table: dict[str, tuple[tuple[str, str], ...]] = {}
    for line in spec.strip().splitlines():
        endings, _, readings = line.partition("=")
        parsed = tuple(
            (case, gender) for case, _, gender in (item.partition(":") for item in readings.split())
        )
        for ending in endings.split():
            table[ending] = parsed
    return table


# How to read an ordinal by its ending: «5-й», «3-го», «2-х».
ORDINAL_ENDINGS: dict[str, tuple[tuple[str, str], ...]] = _readings(
    """
    й ый ой ий = nom:m acc:m gen:f dat:f ins:f prep:f
    я ая ья = nom:f
    ю ую ью = acc:f
    е ое ье = nom:n acc:n nom:pl acc:pl
    ые ьи и = nom:pl acc:pl
    го ого его ьего = gen:m acc:m*
    му ому ему ьему = dat:m
    м ом ем ьем = prep:m ins:m dat:pl
    ым им ьим = ins:m dat:pl
    х ых их ьих = gen:pl prep:pl acc:pl*
    ми ыми ими ьими = ins:pl
    ей ьей = gen:f dat:f ins:f prep:f
    """
)
# Endings that cardinals can also take: «в 2-х», «с 5-ю», «к 3-м».
CARDINAL_ENDINGS: frozenset[str] = frozenset(_split("ти и х ух ёх ех рёх рех ми мя ью ю м ём ум"))

# --- abbreviations -----------------------------------------------------------------------------


def _mister(endings: str, long: str) -> tuple[tuple[str, str], ...]:
    """«г-н», «г-жа» in all cases; a dot after the abbreviation is dropped before a space."""
    pairs = []
    for pair in endings.split():
        short, _, full = pair.partition("=")
        pairs.append((rf"г-{short}(?:\.(?=\s)|(?=\b))", long + full))
    return tuple(pairs)


# (regex, expansion), applied in order; each also matches with a capital first letter.
ABBREVIATIONS: tuple[tuple[str, str], ...] = (
    (r"т\.\s?е\.", "то есть"),
    (r"т\.\s?к\.", "так как"),
    (r"т\.\s?д\.", "так далее"),
    (r"т\.\s?п\.", "тому подобное"),
    (r"т\.\s?н\.", "так называемый"),
    (r"т\.\s?ч\.", "том числе"),
    (r"т\.\s?о\.", "таким образом"),
    (r"н\.\s?в\.", "настоящее время"),
    (r"P\.\s?S\.", "постскр+иптум"),
    (r"б/у(?!\w)", "бэ +у"),
    (r"ж/д(?!\w)", "жэ дэ"),
    (r"х/б(?!\w)", "хэ бэ"),
    (r"до\s+н\.\s?э\.", "до нашей эры"),
    (r"н\.\s?э\.", "нашей эры"),
    (r"(?<=\bи )др\.", "другие"),
    (r"(?<=\bи )пр\.", "прочее"),
    (r"см\.", "смотри"),
    (r"напр\.", "например"),
    (r"ок\.(?=\s*\d)", "около"),
    (r"прибл\.(?=\s*\d)", "приблизительно"),
    (r"макс\.(?=\s*\d)", "максимум"),
    (r"мин\.(?=\s*\d)", "минимум"),
    (r"проф\.", "профессор"),
    (r"акад\.", "академик"),
    (rf"им\.(?=\s+(?:[{UPPER}]\.|[{UPPER}][а-яё]*(?:а|я|ого|его|ой)\b))", "имени"),
    (r"доц\.", "доцент"),
    (r"зав\.", "заведующий"),
    (r"зам\.", "заместитель"),
    *_mister("ном=ином на=ина ну=ину не=ине н=ин", "господ"),
    *_mister("жой=ой жа=а жи=и же=е жу=у", "госпож"),
    (r"тел\.", "телефон"),
    (r"№{2,}", "номера"),
    (r"№", "номер"),
    (r"§{2,}", "параграфы"),
    (r"§", "параграф"),
)
# Expansions that end a sentence: the abbreviation's dot stays a full stop.
SENTENCE_FINAL: frozenset[str] = frozenset(
    ("так далее", "тому подобное", "другие", "прочее", "нашей эры", "до нашей эры")
)

# (regex, lemma, what must follow): name — a capitalized word, number — a number,
# any — anything. Case comes from the preposition before it («в г. Москве» → «в городе»).
PLACES: tuple[tuple[str, str, str], ...] = (
    (r"г\.", "город", "name"),
    (r"ул\.", "улица", "name"),
    (r"пр-т|просп\.|пр\.", "проспект", "name"),
    (r"пер\.", "переулок", "name"),
    (r"пл\.", "площадь", "name"),
    (r"наб\.", "набережная", "name"),
    (r"б-р", "бульвар", "name"),
    (r"ш\.", "шоссе", "name"),
    (r"мкрн?\.|мкр-н", "микрорайон", "any"),
    (r"респ\.", "республика", "name"),
    (r"обл\.", "область", "any"),
    (r"р-н", "район", "any"),
    (r"пос\.", "посёлок", "name"),
    (r"д\.", "деревня", "name"),
    (r"д\.", "дом", "number"),
    (r"кв\.", "квартира", "number"),
    (r"корп\.", "корпус", "number"),
    (r"оф\.", "офис", "number"),
    (r"эт\.", "этаж", "number"),
    (r"под\.", "подъезд", "number"),
    (r"стр\.", "страница", "number"),
    (r"рис\.", "рисунок", "number"),
    (r"табл\.", "таблица", "number"),
    (r"гл\.", "глава", "number"),
    (r"т\.", "том", "number"),
    (r"п\.", "пункт", "number"),
    (r"ст\.", "статья", "number"),
    (r"ч\.", "часть", "number"),
)

# --- acronyms and letters ----------------------------------------------------------------------

# Acronyms read as a word rather than letter by letter.
ACRONYM_WORDS: frozenset[str] = frozenset(
    _split(
        """
    мид гост вуз мхат нато оон юнеско гаи загс нии воз омон егэ огэ гэс аэс тэц
    ран вак зао оао пао рао спид вич опек фифа уефа нэп гулаг ссуз втуз мкад тюз роно
    вохр
    """
    )
)


def _letter_names(spec: str) -> dict[str, str]:
    """Space-separated ``letter=name`` entries; "_" in a name is a space."""
    return {
        letter: name.replace("_", " ")
        for letter, _, name in (pair.partition("=") for pair in spec.split())
    }


# Russian letter names for reading acronyms: «ФСБ» → «эф эс бэ».
LETTERS: dict[str, str] = _letter_names(
    """
    а=а б=бэ в=вэ г=гэ д=дэ е=е ё=ё ж=жэ з=зэ и=и й=и_краткое к=ка л=эль м=эм н=эн о=о п=пэ
    р=эр с=эс т=тэ у=у ф=эф х=ха ц=цэ ч=че ш=шэ щ=щэ ъ=твёрдый_знак ы=ы ь=мягкий_знак э=э ю=ю
    я=я
    """
)
# English names of Latin letters: «API» → «эй пи ай».
LATIN_LETTERS: dict[str, str] = _letter_names(
    """
    a=эй b=би c=си d=ди e=и f=эф g=джи h=эйч i=ай j=джей k=кей l=эль m=эм n=эн o=оу p=пи
    q=кью r=ар s=эс t=ти u=ю v=ви w=дабл_ю x=икс y=уай z=зед
    """
)
# Everyday Latin words whose reading does not follow the transliteration rules. Names of companies
# and products are not listed: their readings go into the user dictionary (``frontend.userdict``).
LATIN_WORDS: dict[str, str] = _letter_names(
    """
    ok=окей okay=окей email=имейл e-mail=имейл mail=м+ейл wi-fi=вай-фай wifi=вай-фай
    bluetooth=блют+ус online=онлайн offline=офлайн office=+офис word=в+орд pay=п+ей
    booking=б+укинг messenger=м+эсенджер blockchain=блокч+ейн bitcoin=битк+оин crypto=кр+ипто
    python=п+айтон java=дж+ава javascript=джаваскр+ипт linux=л+инукс git=г+ит the=зе and=энд
    of=оф is=из hello=хэллоу world=ворлд start=старт nato=нато nasa=наса fifa=фифа uefa=уефа
    unesco=юнеско covid=ковид app=апп web=веб www=вэ_вэ_вэ com=ком user=юзер
    """
)
# Acronyms that do not clash with ordinary English words: read with English letter names in any
# case. Short all-caps words are spelled out even without this list.
SPELLED: frozenset[str] = frozenset(
    _split(
        """
    api usb sms mms pdf ceo cto cfo hr vip gps sql html css xml url ssd hdd cpu gpu faq nfc
    vpn dns ftp crm erp seo smm iot mba phd ssl tls llm gpt lcd rgb dvd cd tv pc pr qr ip id
    ai ml ui ux b2b b2c
    """
    )
)

# English transliteration by letter clusters: longer ones first.
LATIN_SPELLINGS: dict[str, str] = _letter_names(
    """
    ssion=шн tion=шн ture=чер eigh=ей igh=ай sch=ш tch=ч sh=ш ch=ч zh=ж kh=х ph=ф th=т ck=к
    qu=кв oo=у ee=и ea=и ew=ю ou=ау ow=оу ai=ей ay=ей ey=ей oy=ой au=о aw=о wh=в gh=г ya=я
    yu=ю yo=ё ye=е a=а b=б c=к d=д e=е f=ф g=г h=х i=и j=дж k=к l=л m=м n=н o=о p=п q=к
    r=р s=с t=т u=у v=в w=в x=кс y=и z=з
    """
)
LATIN_SPELLING_LENGTHS: tuple[int, ...] = tuple(
    sorted({len(key) for key in LATIN_SPELLINGS}, reverse=True)
)

# Greek letters by name; hard «е» is written «э», as in the names of Russian letters.
GREEK_LETTERS: dict[str, str] = _letter_names(
    """
    α=+альфа β=б+эта γ=г+амма δ=д+эльта ε=+эпсилон ζ=дз+эта η=+эта θ=т+эта ι=й+ота κ=к+аппа
    λ=л+ямбда μ=м+ю ν=н+ю ξ=кс+и ο=+омикрон π=п+и ρ=р+о σ=с+игма ς=с+игма τ=т+ау υ=+ипсилон
    φ=ф+и χ=х+и ψ=пс+и ω=ом+ега
    """
)
# Prefixes of the ohm sign: «5 Ω», «5 кΩ», «5 MΩ».
OHMS: dict[str, str] = {
    "": "Ом", "к": "килоом", "k": "килоом", "М": "мегаом", "M": "мегаом",
}  # fmt: skip

# Symbols left after all rules are read as words.
SYMBOLS: dict[str, str] = {
    "&": " и ",
    "=": " равно ",
    "@": " собака ",
    "+": " плюс ",
    "×": " на ",
    "%": " процентов ",
    "°": " градусов ",
    "$": " долларов ",
    "€": " евро ",
    "₽": " рублей ",
    "₸": " тенге ",
    "£": " фунтов ",
    "₴": " гривен ",
    "±": " плюс-минус ",
    "~": " около ",
    "≈": " около ",
}

# --- case by ending ----------------------------------------------------------------------------

# Nouns numbered by a Roman numeral before them: «во II квартале», «I полугодие».
ROMAN_NOUNS: frozenset[str] = frozenset(
    _split(
        "квартал полугодие тур съезд степень группа раунд курс класс этап глава том часть "
        "раздел сезон"
    )
)
# Female monarch names: «Екатерина II» → «вторая».
QUEENS: tuple[str, ...] = ("екатерин", "елизавет", "анн", "мари", "софь", "ольг")
# Case of a name by its ending: «при Петре I» → prepositional.
NAME_ENDINGS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    gender: tuple(
        (ending, tuple(cases.split(",")))
        for ending, _, cases in (item.partition("=") for item in spec.split())
    )
    for gender, spec in (
        ("m", "ом=ins ем=ins ём=ins а=gen,acc я=gen,acc у=dat ю=dat е=prep и=prep,dat"),
        ("f", "ой=ins ей=ins а=nom я=nom ы=gen и=gen,dat,prep е=dat,prep у=acc ю=acc"),
    )
}
# Oblique plural endings of an unknown word after a number.
OBLIQUE_PLURAL: tuple[tuple[str, str], ...] = (
    ("ами", "ins"),
    ("ями", "ins"),
    ("ыми", "ins"),
    ("ими", "ins"),
    ("ам", "dat"),
    ("ям", "dat"),
    ("ах", "prep"),
    ("ях", "prep"),
)
# Instrumental singular endings and gender: «с 21 студентом», «перед 31 машиной».
SINGULAR_INSTRUMENTAL: tuple[tuple[str, str], ...] = tuple(
    (ending, "m") for ending in ("ом", "ем", "ём", "ым", "им")
) + tuple((ending, "f") for ending in ("ой", "ей", "ою", "ею"))
# Masculine nouns in -а/-я: «21 мужчина», not «одна».
MASCULINE_A: frozenset[str] = frozenset(
    _split(
        "мужчина папа дедушка дядя юноша судья слуга коллега глава староста сирота парнишка "
        "мальчишка"
    )
)
# Feminine nouns in -ь after a number ending in one: «1 ночь», «21 модель». Those in -ость
# are feminine by rule.
FEMININE_SOFT: frozenset[str] = frozenset(
    _split(
        "ночь дочь мать сеть роль цель модель дверь мышь печь речь вещь помощь кровать тетрадь "
        "площадь жизнь смерть болезнь песнь осень соль боль нефть связь запись подпись должность "
        "лошадь мысль очередь деталь запчасть ткань"
    )
)
# The word before «1990 г.» is a noun («весной 1990 г.» → genitive) unless it is a verb
# or a function word.
VERB_ENDINGS: tuple[str, ...] = ("ил", "ыл", "ёл", "ся", "сь")
NOT_NOUNS: frozenset[str] = frozenset(_split("это вот вон стал будет идёт наступает"))
