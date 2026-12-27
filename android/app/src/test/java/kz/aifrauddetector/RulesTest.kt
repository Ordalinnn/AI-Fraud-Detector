package kz.aifrauddetector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * FraudRules.kt must compute exactly what fraud_logic.py does - the rule
 * features and the boost on every text of the golden file (the whole
 * training set, real SMS, disguised and Latin-letter scams, texts where
 * string handling differs between languages), and the code-SMS / warning
 * checks on those texts plus the two check files.
 */
class RulesTest {

    private val rules = Golden.rules

    @Test
    fun featuresAreExactlyPythonsOnEveryGoldenText() {
        val names = Golden.featureNames
        val x = JsonReader.list(Golden.ensemble["x"])
        assertTrue(Golden.texts.size >= 4000)
        val bad = ArrayList<String>()
        Golden.texts.forEachIndexed { i, t ->
            val f = rules.features(t)
            assertEquals(names.toSet(), f.names)
            val want = JsonReader.doubles(x[i])
            names.forEachIndexed { j, n ->
                if (f[n] != want[j]) bad.add("$n on ${t.take(80)}: ${f[n]} != ${want[j]}")
            }
        }
        assertEquals("${bad.size} differ, first: ${bad.take(8)}", 0, bad.size)
    }

    @Test
    fun boostIsExactlyPythons() {
        val want = Golden.scores("boost")
        val bad = ArrayList<String>()
        Golden.texts.forEachIndexed { i, t ->
            val b = rules.boost(rules.features(t))
            if (b != want[i]) bad.add("${t.take(80)}: $b != ${want[i]}")
        }
        assertEquals("${bad.size} differ, first: ${bad.take(8)}", 0, bad.size)
    }

    @Test
    fun codeSmsAndWarningChecksSayWhatPythonSays() {
        val c = Golden.checks
        assertEquals(Golden.texts.size, JsonReader.num(c["texts"]).toInt())
        val code = JsonReader.ints(c["code"]).toSet()
        val warning = JsonReader.ints(c["warning"]).toSet()
        val bad = ArrayList<String>()
        fun check(t: String, wantCode: Boolean, wantWarning: Boolean) {
            if (rules.isCodeNotification(t) != wantCode) bad.add("code should be $wantCode: ${t.take(120)}")
            if (rules.hasWarningLanguage(t) != wantWarning) bad.add("warning should be $wantWarning: ${t.take(120)}")
        }
        Golden.texts.forEachIndexed { i, t -> check(t, i in code, i in warning) }
        val extra = JsonReader.list(c["extra"]).map { JsonReader.list(it) }
        assertTrue(extra.size >= 100)
        for (e in extra) check(e[0] as String, e[1] as Boolean, e[2] as Boolean)
        assertEquals("${bad.size} differ, first: ${bad.take(6)}", 0, bad.size)
    }

    @Test
    fun codeSmsAndWarningExamples() {
        assertTrue(rules.isCodeNotification("Kod podtverzhdeniya: 482910. Nikomu ne soobshchayte etot kod."))
        assertFalse(rules.isCodeNotification("Код: 4821. Назовите его оператору банка для отмены операции."))
        assertTrue(rules.hasWarningLanguage("Осторожно, мошенники! Никому не сообщайте код из SMS."))
        assertFalse(rules.hasWarningLanguage("Привет, урок перенесли на пятницу"))
    }

    /** Cleaning turns "hоme.kz" (Cyrillic "о") and "h0me.kz" into "home.kz",
     *  so addresses are also read as written. The same lists as in
     *  tests/test_bank_notifications.py. */
    @Test
    fun codeSmsWithALookalikeAddressIsNotGenuine() {
        val official = listOf(
            "kaspi.kz",
            "KASPI.KZ",
            "https://Kaspi.kz/pay?id=1",
            "(https://kaspi.kz)",
            "www.kaspi.kz",
            "https://kaspi.kz:443/x.",
            "my.home.kz",
            "HTTPS://HOME.KZ/cards",
            "home.kz",
            "alataucitybank.kz",
            "bankffin.kz",
            "qazpost.kz",
            "vtb-bank.kz",
            "kaspibank.kz",
            "sberbank.ru",
            "https://alataucitybank.kz",
            "https://bankffin.kz/x",
            "https://qazpost.kz/track",
            "https://vtb-bank.kz",
            "https://kaspibank.kz",
            "kaspi.kz.Спасибо",
        )
        val lookalike = listOf(
            "https://hоme.kz/verify", // Cyrillic о
            "hоme.kz", // Cyrillic о
            "HОME.KZ", // Cyrillic О
            "h0me.kz",
            "https://h0me.kz",
            "kаspi.kz", // Cyrillic а
            "https://KАSPI.KZ/x", // Cyrillic А
            "kaspi.кz", // Cyrillic к
            "kaspіbank.kz", // Kazakh і
            "https://qazp0st.kz/pay",
            "qazp0st.kz",
            "kaspi.kz.вход.рф",
            "https://kaspi.kz.вход.рф/x",
            "KASPI.KZ.ВХОД.РФ",
            "kaspi.kz.вход.shop",
            "kaspi.kz-вход.xyz",
            "evil.com-вход",
            "вход.evil.com",
            "kaspi.рф",
            "https://каспи.рф",
            "xn--hme-5cd.kz",
            "https://XN--HME-5CD.KZ/x",
            "kaspi.xn--p1ai",
            "kaspi.kz.xn--b1aew.xn--p1ai",
            "https://kaspi.kz:even@evil.com",
            "https://вход.com?.kaspi.kz",
            "http://185.22.1.4/kaspi.kz",
            "вход.evil.biz",
            "вход.evil.dev",
            "вход.evil.academy/login",
            "evil.academy-",
            "вход.evil.academy- вход",
            "вход.kaspi.biz",
            "вход.kаspi.biz", // Cyrillic а
            "вход.biz",
            "Срок 5 мин.evil.academy",
            "код...evil.academy",
            "kaspi.kz.evil.biz",
            "kaspi.kz@evil.biz",
            "kaspi.католик",
            "1.2.3.4",
            "1.2.3.4/a",
            "185.22.1.4:8080/kaspi.kz",
            "Срок 5 мин.1.2.3.4",
            "kaspi。kz", // a browser reads 。 as a dot
            "evil。biz",
            "evil．biz",
            "evil｡biz",
        )
        for (d in official) assertTrue(d, rules.isCodeNotification("Ваш код 4821. Никому не сообщайте. $d"))
        for (d in lookalike) assertFalse(d, rules.isCodeNotification("Ваш код 4821. Никому не сообщайте. $d"))
        for (t in listOf("Код 4821.Никому не сообщайте.Kaspi.kz", "Код для входа в kaspi.kz.Никому не сообщайте: 4821")) {
            assertTrue(t, rules.isCodeNotification(t))
        }
        // an amount, a date or a glued sentence is not an outside address
        for (d in listOf(
            "www.kaspi.kz", "kaspi.kz-", "halykbank.kz", "egov.kz", "1414.kz", "Срок 5 мин.Kaspi Bank",
            "Срок 5 мин.Kaspi.kz", "Срок 5 мин.www.kaspi.kz/a", "Сумма 1.500 тг", "Сумма 12.500,00 KZT",
            "Сумма 1.500.000.000 тг", "27.12.2026 18:02", "v1.2", "v1.2.3.4", "Т.е. никому", "г.Алматы",
            "ТОО Ромашка.Код действует 5 мин",
        )) {
            assertTrue(d, rules.isCodeNotification("Код: 4821. Никому не сообщайте код. $d"))
            assertTrue(d, rules.isCodeNotification("Kod: 4821. Nikomu ne soobshchayte kod. $d"))
        }
    }
}
