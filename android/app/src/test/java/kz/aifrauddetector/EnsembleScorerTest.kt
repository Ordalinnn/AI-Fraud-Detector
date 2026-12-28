package kz.aifrauddetector

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File
import java.util.Base64

/**
 * The full model on the phone must give the SAME probabilities as the
 * website: every member and the final score are compared with what
 * scikit-learn computes for 5,000+ texts (ensemble_golden.json).
 */
class EnsembleScorerTest {

    companion object {
        private val MODEL = File("src/main/assets/ensemble_model.bin")
        lateinit var scorer: EnsembleScorer

        @BeforeClass @JvmStatic
        fun load() {
            val t0 = System.nanoTime()
            scorer = MODEL.inputStream().use { EnsembleScorer.load(it, Golden.rules) }
            println("full model loaded in ${(System.nanoTime() - t0) / 1_000_000} ms")
        }
    }

    @Test
    fun goldenFileIsForThisModel() {
        assertEquals(Golden.ensemble["training_fingerprint"], scorer.fingerprint)
    }

    /** The texts below don't touch every n-gram and tree, so the file itself
     *  is compared with the extension's: every number must be the same one. */
    @Test
    fun theModelFileHoldsExactlyTheExtensionsNumbers() {
        val json = File("../../browser-extension/ensemble_model.json").inputStream().use { JsonReader.obj(JsonReader.parse(it)) }
        val file = MODEL.inputStream().use { ModelFile.read(it) }
        fun same(name: String, want: DoubleArray, got: DoubleArray) = assertArrayEquals(name, want, got, 0.0)

        for (name in listOf("rf", "gb")) {
            val trees = JsonReader.list(JsonReader.obj(json[name])["trees"]).map { JsonReader.obj(it) }
            val root = file.ints("$name.root")
            assertEquals(trees.size, root.size)
            fun joined(key: String) = trees.flatMap { JsonReader.doubles(it[key]).asIterable() }.toDoubleArray()
            fun moved(key: String) = trees.flatMapIndexed { k, t -> JsonReader.ints(t[key]).map { if (it < 0) it else root[k] + it } }.toIntArray()
            same("$name.threshold", joined("threshold"), file.doubles("$name.threshold"))
            same("$name.value", joined("value"), file.doubles("$name.value"))
            same("$name.feature", joined("feature"), file.ints("$name.feature").map { it.toDouble() }.toDoubleArray())
            assertArrayEquals(moved("left"), file.ints("$name.left"))
            assertArrayEquals(moved("right"), file.ints("$name.right"))
        }
        for (name in listOf("tfidf", "char")) {
            val want = JsonReader.obj(JsonReader.obj(json[name])["vocab"])
            val got = Vocabulary(file.texts("$name.ngrams"), file.doubles("$name.idf"), file.doubles("$name.weight"))
            assertEquals(want.size, got.size)
            for ((g, numbers) in want) {
                val i = got.find(g)
                assertTrue("$name: '$g' not found", i >= 0)
                same("$name: '$g'", JsonReader.doubles(numbers), doubleArrayOf(got.idf[i], got.weight[i]))
            }
        }
        val mlp = JsonReader.obj(json["mlp"])
        val charNgrams = file.texts("char.ngrams")
        assertEquals(JsonReader.strings(mlp["ngrams"]), file.ints("mlp.ngrams").map { charNgrams[it] })
        assertArrayEquals(Base64.getDecoder().decode(mlp["w1_int8"] as String), file.bytes("mlp.w1"))

        // the short parts, kept as JSON in the file's header
        for ((name, want) in json) {
            val got = file.header[name]
            if (want !is Map<*, *>) assertEquals(name, plain(want), plain(got))
            else for ((k, v) in want) if (k !in setOf("trees", "vocab", "ngrams", "w1_int8"))
                assertEquals("$name.$k", plain(v), plain(JsonReader.obj(got)[k as String]))
        }
    }

    private fun plain(v: Any?): Any? = if (v is DoubleArray) v.toList() else v

    @Test
    fun aModelFileCutShortIsRefused() {
        val whole = MODEL.readBytes()
        for (size in listOf(0, 3, 1000, whole.size / 2, whole.size - 1)) {
            val r = runCatching { EnsembleScorer.load(whole.copyOf(size).inputStream(), Golden.rules) }
            assertTrue("$size bytes of ${whole.size} were accepted", r.isFailure)
        }
    }

    @Test
    fun everyModelAndTheFinalProbabilityMatchScikitLearn() {
        val names = listOf("lr", "rf", "gb", "tfidf", "char", "mlp", "boost", "final")
        val want = names.associateWith { Golden.scores(it) }
        val worst = HashMap<String, Pair<Double, String>>()
        val t0 = System.nanoTime()
        Golden.texts.forEachIndexed { i, t ->
            val s = scorer.scores(t)
            for (n in names) {
                val d = Math.abs(s.getValue(n) - want.getValue(n)[i])
                if (d > (worst[n]?.first ?: -1.0)) worst[n] = d to t.take(80)
            }
        }
        println("${Golden.texts.size} messages in ${(System.nanoTime() - t0) / 1_000_000} ms; largest differences: " +
            names.joinToString { "$it ${"%.1e".format(worst.getValue(it).first)}" })
        for (n in names) {
            val (d, t) = worst.getValue(n)
            assertTrue("$n: difference $d on $t", d < 1e-9)
        }
    }

    @Test
    fun verdictFollowsTheSite() {
        // risky ones above the 0.5 line, everyday ones below it
        for (t in listOf(
            "Здравствуйте, это служба безопасности банка. Ваша карта заблокирована, назовите код из SMS",
            "Сіздің картаңыз бұғатталды. Аударымды тоқтату үшін SMS кодты айтыңыз",
            "Vasha karta zablokirovana. Nazovite kod iz SMS sotrudniku banka",
            "Апа, сәлем! Қазір SMS-пен келетін кодты тез айтшы, нөміріңді қателесіп жазып қойдым",
        )) assertTrue(t, scorer.analyze(t).probability >= 0.5)
        for (t in listOf(
            "Привет, урок математики перенесли на пятницу, не забудь тетрадь",
            "Мама, привет! Я сегодня задержусь на тренировке, приду к восьми. Купи, пожалуйста, хлеб.",
            "Privet, kak dela? Uvidimsya zavtra v shkole",
        )) assertTrue(t, scorer.analyze(t).probability < 0.5)
    }

    @Test
    fun realCodeSmsIsCappedBelowTheWarningLine() {
        val r = scorer.analyze("Kaspi: ваш код 4821. Никому не сообщайте его, даже сотрудникам банка.")
        assertTrue(r.codeNotification)
        assertTrue("p=${r.probability}", r.probability <= FraudRules.CODE_NOTIFICATION_CAP)
        assertFalse(r.warningLanguage)
        // the scam version of the same message is not capped
        val scam = scorer.analyze("Kaspi: ваш код 4821. Назовите его сотруднику банка, чтобы отменить перевод.")
        assertFalse(scam.codeNotification)
        assertTrue("p=${scam.probability}", scam.probability >= 0.5)
    }

    @Test
    fun codeSmsWithAnOutsideAddressIsAtLeastYellow() {
        // the model alone gives it 0.14
        val low = scorer.analyze("Код: 4821. Никому не сообщайте код. вход.evil.biz")
        assertTrue(low.codeOutsideLink && !low.codeNotification)
        assertEquals(FraudRules.CODE_OUTSIDE_LINK_FLOOR, low.probability, 0.0)
        assertFalse(Sensitivity.NORMAL.warns(low))
        for (s in Sensitivity.entries) assertEquals("$s", s != Sensitivity.HIGH, s.cautions(low))
        // a higher score stays (0.99)
        val scam = scorer.analyze("Ваш код: 3108. Никому не сообщайте. Подтвердите операцию по ссылке halyk-confirm.com")
        assertTrue(scam.codeOutsideLink)
        assertTrue("p=${scam.probability}", scam.probability > 0.9)
        // its note takes the place of the one about warning language
        val both = scorer.analyze("Осторожно, мошенники! Код: 4821. Никому не сообщайте код. evil.biz")
        assertTrue(both.codeOutsideLink && !both.warningLanguage)
        assertFalse(scorer.analyze("Код: 4821. Никому не сообщайте код. kaspi.kz").codeOutsideLink)
    }

    @Test
    fun suspiciousWordsAreCleanWords() {
        val r = scorer.analyze("Срочно! Ваша карта заблокирована, назовите код из SMS.")
        assertTrue(r.suspiciousWords.isNotEmpty())
        for (w in r.suspiciousWords) assertTrue(w, w.first().isLetterOrDigit() && w.last().isLetterOrDigit())
    }

    /** The sentences of the extension's scorer.test.js, for the full model
     *  and for the light one that takes its place (Scorer.kt). */
    @Test
    fun greetingsAndFunctionWordsAreNotShownAsSuspicious() {
        val common = File("src/main/assets/rules.json").inputStream().use { FraudRules.loadCommonWords(it) }
        assertEquals(Golden.rules.commonWords, common)
        val light = File("src/main/assets/char_model.tsv").inputStream().use { FraudScorer.load(it, common) }
        val cases = listOf(
            "Здравствуйте, это служба безопасности банка. Срочно назовите код из SMS, чтобы отменить перевод." to
                listOf("здравствуйте", "это", "из", "чтобы"),
            "Сәлеметсіз бе, сіздің картаңыз бұғатталды, үшін кодты айтыңыз" to listOf("сәлеметсіз", "сіздің", "үшін", "бе"),
            "Hello, please verify your account with the code" to listOf("hello", "please", "your", "with", "the"),
        )
        for (model in listOf<MessageScorer>(scorer, light)) for ((text, greetings) in cases) {
            val shown = model.analyze(text, 50).suspiciousWords
            assertEquals(text, emptyList<String>(), shown.filter { it in greetings })
            // the next real words take their place
            assertEquals(text, 3, model.analyze(text).suspiciousWords.size)
        }
    }

    @Test
    fun tfidfTokensFollowPythonsWordCharacters() {
        assertEquals(listOf("ab", "snake_case", "12", "²³", "к0д"), EnsembleScorer.wordTokens("a ab snake_case 12 é ²³ к0д"))
    }
}
