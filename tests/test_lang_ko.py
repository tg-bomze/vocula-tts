"""Tests for the Korean (``ko``) language frontend and symbol-table compatibility."""

from __future__ import annotations

import unittest

from vocula.frontend import encode, languages, stressed_text
from vocula.frontend.fingerprint import fingerprint
from vocula.frontend.language import split_sentences
from vocula.lang.ko.samples import SAMPLES
from vocula.symbols import LANGUAGE_IDS, LANGUAGES, inventory


def _phones(text: str) -> list[str]:
    utt = encode(text, language="ko", languages=LANGUAGES)
    assert not utt.unknown, (text, utt.unknown)
    return [sym for sym in utt.symbols if sym not in ("<bos>", "<eos>")]


class KoreanFrontendTest(unittest.TestCase):
    def test_korean_registry_and_legacy_prefix_invariance(self) -> None:
        self.assertEqual(LANGUAGES[-1], "ko")
        self.assertEqual(LANGUAGE_IDS["ko"], 16)
        lang = languages.get("ko")
        self.assertEqual(lang.name, "Korean")
        self.assertEqual(lang.script, "Hang")

        # Appending Korean at index 16 must keep the legacy ru+kk token contract bit-identical.
        self.assertEqual(
            fingerprint(("ru", "kk")),
            "91379e833c1eda50e3bf19f2e3ecabadaed91146c09a3ad2e0507a84edfd437d",
        )
        inv_16 = inventory(LANGUAGES[:-1])
        inv_17 = inventory(LANGUAGES)
        self.assertGreater(inv_17.vocab_size, inv_16.vocab_size)
        self.assertEqual(inv_17.n_chars, inv_16.n_chars + 67)

    def test_korean_standard_pronunciation_rules(self) -> None:
        cases: tuple[tuple[str, list[str]], ...] = (
            ("한국어", ["h", "a", "n", "ɡ", "u", "ɡ", "ʌ"]),
            ("읽어", ["i", "l", "ɡ", "ʌ"]),
            ("값이", ["ɡ", "a", "p̚", "s͈", "i"]),
            ("좋아", ["dʑ", "o", "a"]),
            ("많아", ["m", "a", "n", "a"]),
            ("학교", ["h", "a", "k̚", "k͈", "jo"]),
            ("국물", ["ɡ", "u", "ŋ", "m", "u", "l"]),
            ("읽는", ["i", "ŋ", "n", "ɨ", "n"]),
            ("협력", ["h", "jʌ", "m", "n", "jʌ", "k̚"]),
            ("신라", ["ɕ", "i", "l", "ɾ", "a"]),
            ("설날", ["s", "ʌ", "l", "ɾ", "a", "l"]),
            ("같이", ["ɡ", "a", "tɕʰ", "i"]),
            ("굳이", ["ɡ", "u", "dʑ", "i"]),
            ("놓고", ["n", "o", "kʰ", "o"]),
            ("먹히다", ["m", "ʌ", "kʰ", "i", "d", "a"]),
            ("읽고", ["i", "l", "k͈", "o"]),
            ("밟다", ["b", "a", "p̚", "t͈", "a"]),
            ("계란", ["ɡ", "e", "ɾ", "a", "n"]),
            ("희망", ["h", "i", "m", "a", "ŋ"]),
            ("의자", ["ɰi", "dʑ", "a"]),
            ("그렇죠", ["ɡ", "ɨ", "ɾ", "ʌ", "tɕʰ", "jo"]),
            ("가져와", ["ɡ", "a", "dʑ", "jʌ", "wa"]),
            ("츄러스", ["tɕʰ", "u", "ɾ", "ʌ", "s", "ɨ"]),
            ("십육", ["ɕ", "i", "m", "n", "ju", "k̚"]),
            ("꽃잎", ["k͈", "o", "n", "n", "i", "p̚"]),
        )
        for word, expected in cases:
            with self.subTest(word=word):
                self.assertEqual(_phones(word), expected)

    def test_korean_numbers_counters_and_acronyms(self) -> None:
        joined = " ".join(_phones("2026년 6월 10일 3시 15분에 사과 2개와 15,000원"))
        self.assertIn("ɕ i m n ju ŋ n jʌ n", joined)
        self.assertIn("ju wʌ l", joined)
        self.assertIn("s e <sp> ɕ i", joined)
        self.assertIn("d u <sp> ɡ e wa", joined)

        acro_joined = " ".join(_phones("AI와 TTS를 3.14% 개선"))
        self.assertIn("e i a i wa", acro_joined)
        self.assertIn("tʰ i tʰ i e s ɨ ɾ ɨ l", acro_joined)
        self.assertIn("s a m <sp> dʑ ʌ m <sp> i l s a <sp> pʰ ʌ s e n tʰ ɨ", acro_joined)

    def test_korean_auto_detection_questions_stress_and_samples(self) -> None:
        auto_utt = encode("안녕하세요!", language="auto", languages=LANGUAGES)
        self.assertEqual(set(auto_utt.lang.tolist()), {16})
        self.assertEqual(auto_utt.sent_type, 3)  # exclamation

        wh_q = encode("이번 주말에 어디에 가세요?", language="ko", languages=LANGUAGES)
        yn_q = encode("오늘 저녁에 시간 괜찮으세요?", language="ko", languages=LANGUAGES)
        self.assertEqual(wh_q.sent_type, 1)  # wh-question
        self.assertEqual(yn_q.sent_type, 2)  # yes/no question

        marked = encode("+오늘 날씨가 오+늘 좋네요!", language="ko", languages=LANGUAGES)
        roundtrip = encode(stressed_text(marked), stressed=True, language="ko", languages=LANGUAGES)
        self.assertEqual(marked.ids.tolist(), roundtrip.ids.tolist())
        self.assertEqual(marked.stress.tolist(), roundtrip.stress.tolist())

        parts = split_sentences("안녕하세요. 오늘 날씨가 좋네요! 어디로 갈까요?")
        self.assertEqual(len(parts), 3)

        for sample in SAMPLES:
            utt = encode(sample, language="ko", languages=LANGUAGES)
            self.assertEqual(utt.unknown, ())
            self.assertGreaterEqual(int(utt.syll.max()), 0)


if __name__ == "__main__":
    unittest.main()
