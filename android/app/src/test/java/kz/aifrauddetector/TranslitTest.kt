package kz.aifrauddetector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File

/**
 * Translit.kt must turn every text into exactly what translit.py does.
 * translit_golden.json is the browser extension's golden file (written from
 * the Python version by scripts/write_translit_js.py): tricky cases, every
 * training message (none may change) and Latin-script copies of training
 * messages in six spellings.
 */
class TranslitTest {

    companion object {
        lateinit var translit: Translit
        lateinit var golden: Map<String, Any?>

        @BeforeClass @JvmStatic
        fun load() {
            translit = File("src/main/assets/translit.json").inputStream().use { Translit.load(it) }
            golden = File("../../browser-extension/tests/translit_golden.json").inputStream().use {
                JsonReader.obj(JsonReader.parse(it))
            }
        }
    }

    @Test
    fun goldenFileCoversTrainingMessagesAndSixSpellings() {
        assertTrue(JsonReader.strings(golden["texts"]).size >= 3000)
        assertEquals(6, JsonReader.strings(golden["conventions"]).size)
    }

    @Test
    fun sameTextAsPythonOnEveryGoldenText() {
        val texts = JsonReader.strings(golden["texts"])
        val normalized = JsonReader.strings(golden["normalized"])
        val expected = JsonReader.strings(golden["expected"])
        val bad = ArrayList<String>()
        for (k in texts.indices) {
            val norm = TextNormalizer.normalize(texts[k])
            if (norm != normalized[k]) bad.add("normalize: ${texts[k].take(80)}")
            val got = translit.detransliterate(normalized[k])
            if (got != expected[k]) bad.add("${texts[k].take(80)}: ${got.take(80)} != ${expected[k].take(80)}")
        }
        assertEquals("${bad.size} differ, first: ${bad.take(5)}", 0, bad.size)
    }

    @Test
    fun sameDecisionAsPythonOnEveryGoldenText() {
        val normalized = JsonReader.strings(golden["normalized"])
        val analysis = JsonReader.list(golden["analysis"]).map { JsonReader.obj(it) }
        val bad = ArrayList<String>()
        var converted = 0
        for (k in normalized.indices) {
            val a = analysis[k]
            val want = Translit.Analysis(
                convert = a["convert"] as Boolean, lang = a["lang"] as String,
                words = JsonReader.num(a["words"]).toInt(), hits = JsonReader.num(a["hits"]).toInt(),
                ru = JsonReader.num(a["ru"]).toInt(), kz = JsonReader.num(a["kz"]).toInt(),
                en = JsonReader.num(a["en"]).toInt(), kz2021 = a["kz2021"] as Boolean,
            )
            val got = translit.analyse(normalized[k])
            if (got != want) bad.add("${normalized[k].take(60)}: $got != $want")
            if (got.convert) converted++
        }
        assertEquals("${bad.size} differ, first: ${bad.take(5)}", 0, bad.size)
        assertTrue("converted $converted", converted >= 500)
    }

    @Test
    fun englishIsLeftAloneRussianAndKazakhBecomeCyrillic() {
        for (t in listOf("Sorry, I'll call later", "URGENT! Your Kaspi card is blocked, send the code now")) {
            assertEquals(t, translit.detransliterate(t))
        }
        assertEquals("Ваша карта заблокирована, срочно сообщите код",
            translit.detransliterate("Vasha karta zablokirovana, srochno soobshchite kod"))
        assertEquals("Сіздің картаңыз бұғатталды", translit.detransliterate("Sizdiñ kartañız buğattaldı"))
        // links and brand names stay as they are
        assertTrue(translit.detransliterate("Vasha karta zablokirovana, srochno: kaspi-help.xyz/login")
            .endsWith("kaspi-help.xyz/login"))
        assertTrue(translit.detransliterate("Pozvonite v Kaspi Bank srochno, vasha karta").contains("Kaspi Bank"))
    }
}
