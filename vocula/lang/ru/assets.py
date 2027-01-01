"""Russian data downloaded on first use."""

from __future__ import annotations

from ..base import Asset
from ..common.assets import data_asset

ACCENT_MODEL = data_asset(
    "ru/accent.onnx",
    sha256="4e393144e45626f6f1062a0784ef06f921b97321a8e7b87ac2a09a892286500a",
    size=803_402,
    source="RUAccent nn_accent stress model, MIT",
)
STRESS_DICTIONARY = data_asset(
    "ru/stress.txt.gz",
    sha256="5db248f5131abe59bf7b20a6ee1ffec8f946bfeb7e5bb69cbe6c6a6a1735e539",
    size=1_436_313,
    source="stress dictionary built from the RUAccent dictionaries, MIT",
)
STRESS_EXTRA = data_asset(
    "ru/stress-extra.txt.gz",
    sha256="f5469c56d7c4d8425201cf0902e043e4a6ec9186d40487e341888e52eeecfc98",
    size=27_338,
    source="stress of rarer words, from the RUAccent dictionaries, MIT",
)
HOMOGRAPH_MODEL = data_asset(
    "ru/homograph-small/model.int8.onnx",
    sha256="234574b02e313d98d047ddc93385bd9e7c4719d565875863d30097e0e0ed343a",
    size=5_090_626,
    source="Vocula homograph model (vocula.homograph), MIT",
)
HOMOGRAPH_CONFIG = data_asset(
    "ru/homograph-small/config.json",
    sha256="cc2f1eda0b90df178a4c1f21aa3cc5fb49ede9aa1bfb3ce8537827416fb5f936",
    size=229,
    source="configuration of the Vocula homograph model, MIT",
)
LARGE_HOMOGRAPH_MODEL = data_asset(
    "ru/homograph/model.onnx",
    sha256="2cb6a174c4cdb45bd3132b4f7c8a3779fc4b6869863180ed7d0e421bcd453dbd",
    size=359_306_923,
    source="RUAccent turbo3.1 homograph model, MIT",
)
LARGE_HOMOGRAPH_TOKENIZER = data_asset(
    "ru/homograph/tokenizer.json",
    sha256="eb84a77af38a91f6f327486c7827d8541f8d446250f8d408909999b6be817afa",
    size=5_532_343,
    source="tokenizer of the RUAccent turbo3.1 homograph model, MIT",
)
YO_MODEL = data_asset(
    "ru/yo/model.onnx",
    sha256="42cc85bf0c4b319dfe3d89fa17b162a92fd5e1c651a657cb3d5f44978d4e70ac",
    size=14_332_169,
    source="RUAccent «ё» homograph model, MIT",
)
YO_TOKENIZER = data_asset(
    "ru/yo/tokenizer.json",
    sha256="f2bf174f2fe62ff11c28d56555f9c0cf16b24e162ef53bcf42ff85ebcf6ebfa8",
    size=126_952,
    source="tokenizer of the RUAccent «ё» homograph model, MIT",
)
YO_WORDS = data_asset(
    "ru/yo/homographs.json.gz",
    sha256="c4ee777bbbab87f9eac838f370ad92974e079d02b21903e480c54b5f0c8c60d1",
    size=5_747,
    source="word list of the RUAccent «ё» homograph model, MIT",
)
YO_COUNTS = data_asset(
    "ru/yo-counts.tsv",
    sha256="b8af2652036355b92ae69ebc9465bb3fcd06b11c06cced9b69ca3a931b92be4f",
    size=10_432,
    source="frequencies of «ё» spellings, MIT",
)
ASSETS: tuple[Asset, ...] = (STRESS_DICTIONARY, ACCENT_MODEL)
HOMOGRAPH_MODELS: dict[str, tuple[Asset, ...]] = {
    "small": (HOMOGRAPH_MODEL, HOMOGRAPH_CONFIG),
    "large": (LARGE_HOMOGRAPH_MODEL, LARGE_HOMOGRAPH_TOKENIZER),
}
OPTIONAL_ASSETS: tuple[Asset, ...] = (
    STRESS_EXTRA,
    YO_COUNTS,
    HOMOGRAPH_MODEL,
    HOMOGRAPH_CONFIG,
    YO_MODEL,
    YO_TOKENIZER,
    YO_WORDS,
)
