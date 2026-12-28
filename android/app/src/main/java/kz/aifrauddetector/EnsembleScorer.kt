package kz.aifrauddetector

import java.io.InputStream
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * The website's full model, run on the phone: the same 6 base models and
 * the same learned combiner ("stacker") as fraud_model.FraudEnsemble.score().
 *
 *   lr     StandardScaler + logistic regression on the 25 rule features
 *   rf     StandardScaler + random forest (50 trees) on the same features
 *   gb     StandardScaler + gradient boosting (50 trees) on the same features
 *   tfidf  word 1-2-gram TF-IDF + multinomial Naive Bayes
 *   char   character 2-5-gram TF-IDF + logistic regression (FraudScorer)
 *   mlp    the same TF-IDF vector, 5,000 kept n-grams -> a neural network
 *          with one hidden layer (16 ReLU units, 8-bit first layer)
 *   boost  the rule boost (FraudRules.boost)
 *   final  logistic regression over the logits of the six + the boost
 *
 * Port of the browser extension's ensemble.js. Every number comes from
 * assets/ensemble_model.bin - the extension's numbers in a form that loads
 * fast (ModelFile.kt, scripts/build_android_model.py). EnsembleScorerTest
 * checks every score against scikit-learn on 5,000+ texts, so the app, the
 * site and the extension give the same probability for the same message.
 *
 * Pure Kotlin, no Android classes: runs in JVM unit tests unchanged.
 */
class EnsembleScorer private constructor(file: ModelFile, private val rules: FraudRules) : MessageScorer {

    /** Decision trees, all in the same lists: tree k starts at root[k]. */
    private class Trees(file: ModelFile, name: String) {
        private val root = file.ints("$name.root")
        private val feature = file.ints("$name.feature")
        private val threshold = file.doubles("$name.threshold")
        private val left = file.ints("$name.left")
        private val right = file.ints("$name.right")
        private val value = file.doubles("$name.value")
        val count = root.size

        /** [start] + [rate] * each tree's answer. scikit-learn compares
         *  float32 inputs with the stored thresholds. */
        fun sum(xs: DoubleArray, start: Double = 0.0, rate: Double = 1.0): Double {
            var s = start
            for (r in root) {
                var n = r
                while (left[n] != -1) n = if (xs[feature[n]].toFloat().toDouble() <= threshold[n]) left[n] else right[n]
                s += rate * value[n]
            }
            return s
        }
    }

    /** A model on the standardised rule features. */
    private open class OnFeatures(p: Map<String, Any?>) {
        private val mean = JsonReader.doubles(p["mean"])
        private val scale = JsonReader.doubles(p["scale"])
        fun scaled(x: DoubleArray) = DoubleArray(x.size) { (x[it] - mean[it]) / scale[it] }
    }

    private val m = file.header
    val fingerprint: String = m["training_fingerprint"] as String
    private val featureNames = JsonReader.strings(m["features"])

    private val lr = JsonReader.obj(m["lr"])
    private val lrScaler = OnFeatures(lr)
    private val lrCoef = JsonReader.doubles(lr["coef"])
    private val lrIntercept = JsonReader.num(lr["intercept"])

    private val rf = JsonReader.obj(m["rf"])
    private val rfScaler = OnFeatures(rf)
    private val rfTrees = Trees(file, "rf")

    private val gb = JsonReader.obj(m["gb"])
    private val gbScaler = OnFeatures(gb)
    private val gbInit = JsonReader.num(gb["init"])
    private val gbRate = JsonReader.num(gb["learning_rate"])
    private val gbTrees = Trees(file, "gb")

    private val tfidf = JsonReader.obj(m["tfidf"])
    private val tfidfMin = JsonReader.ints(tfidf["ngram_range"])[0]
    private val tfidfMax = JsonReader.ints(tfidf["ngram_range"])[1]
    private val tfidfPrior = JsonReader.num(tfidf["prior"])
    private val tfidfVocab = vocabulary(file, "tfidf") // weight = log-odds

    private val char = JsonReader.obj(m["char"])
    private val charVocab = vocabulary(file, "char") // weight = coefficient
    private val charScorer = JsonReader.ints(char["ngram_range"]).let { (lo, hi) ->
        FraudScorer(charVocab, JsonReader.num(char["intercept"]), lo, hi, normalize = false, commonWords = rules.commonWords)
    }

    private val mlp = JsonReader.obj(m["mlp"])
    private val mlpHidden = JsonReader.num(mlp["hidden"]).toInt()
    private val mlpNgrams = file.ints("mlp.ngrams") // the kept n-grams, as places in charVocab
    /** Place in charVocab -> row of the first layer; -1 if not kept. */
    private val mlpRow = IntArray(charVocab.size).also { rows ->
        rows.fill(-1)
        for (row in mlpNgrams.indices) rows[mlpNgrams[row]] = row
    }
    private val mlpW1 = file.bytes("mlp.w1")
    private val mlpW1Scale = JsonReader.doubles(mlp["w1_scale"])
    private val mlpB1 = JsonReader.doubles(mlp["b1"])
    private val mlpW2 = JsonReader.doubles(mlp["w2"])
    private val mlpB2 = JsonReader.num(mlp["b2"])

    private val stacker = JsonReader.obj(m["stacker"])
    private val stackInputs = JsonReader.strings(stacker["inputs"])
    private val stackCoef = JsonReader.doubles(stacker["coef"])
    private val stackIntercept = JsonReader.num(stacker["intercept"])

    init {
        require(m["format"] == FORMAT) { "unknown model format ${m["format"]}" }
        // The app always cleans up the text the same way the site does
        require(m["normalize"] == true && m["translit"] == true) { "model needs text clean-up this app does not do" }
        require(mlpW1.size == mlpNgrams.size * mlpHidden) { "bad mlp weights" }
        require(lrCoef.size == featureNames.size && stackCoef.size == stackInputs.size) { "bad model sizes" }
    }

    private fun lr(x: DoubleArray): Double {
        val xs = lrScaler.scaled(x)
        var z = lrIntercept
        for (i in xs.indices) z += lrCoef[i] * xs[i]
        return sigmoid(z)
    }

    private fun rf(x: DoubleArray): Double = rfTrees.sum(rfScaler.scaled(x)) / rfTrees.count

    private fun gb(x: DoubleArray): Double = sigmoid(gbTrees.sum(gbScaler.scaled(x), gbInit, gbRate))

    private fun tfidf(prepared: String): Double {
        var dot = 0.0
        var sq = 0.0
        for ((i, c) in tfidfVocab.count(wordNgrams(wordTokens(prepared.lowercase()), tfidfMin, tfidfMax))) {
            val w = c * tfidfVocab.idf[i]
            dot += w * tfidfVocab.weight[i]
            sq += w * w
        }
        return sigmoid(tfidfPrior + if (sq > 0) dot / sqrt(sq) else 0.0)
    }

    /** The neural member. Its input is the char model's TF-IDF vector (same
     *  n-grams, same idf, normalised over ALL of them, as scikit-learn does
     *  before the 5,000 are kept); only the kept n-grams feed the network. */
    private fun mlp(prepared: String): Double {
        var sq = 0.0
        val rows = ArrayList<Int>()
        val tf = ArrayList<Double>()
        for ((i, c) in charVocab.count(charScorer.ngrams(prepared))) {
            val w = (1.0 + ln(c.toDouble())) * charVocab.idf[i]
            sq += w * w
            if (mlpRow[i] >= 0) { rows.add(mlpRow[i]); tf.add(w) }
        }
        val norm = if (sq > 0) sqrt(sq) else 1.0
        val h = mlpB1.copyOf()
        for (k in rows.indices) {
            val x = tf[k] / norm
            val base = rows[k] * mlpHidden
            for (j in 0 until mlpHidden) h[j] += x * (mlpW1[base + j] * mlpW1Scale[j])
        }
        var z = mlpB2
        for (j in 0 until mlpHidden) if (h[j] > 0) z += h[j] * mlpW2[j]
        return sigmoid(z)
    }

    /** Every stacker input and "final" for one message (fraud_model names). */
    fun scores(text: String): Map<String, Double> {
        val f = rules.features(text)
        val x = f.vector(featureNames)
        val prepared = rules.prepare(text)
        val s = linkedMapOf(
            "lr" to lr(x), "rf" to rf(x), "gb" to gb(x), "tfidf" to tfidf(prepared),
            "char" to charScorer.probability(prepared), "mlp" to mlp(prepared), "boost" to rules.boost(f),
        )
        var z = stackIntercept
        stackInputs.forEachIndexed { i, k ->
            val v = s[k] ?: throw IllegalStateException("unknown stacker input $k")
            z += stackCoef[i] * if (k == "boost") v else logit(v)
        }
        s["final"] = sigmoid(z)
        return s
    }

    /** Final probability (a real one-time-code SMS capped below the 0.5
     *  line and one with an outside address raised to yellow, as on the
     *  site), the words that pushed it up, and the notes. */
    override fun analyze(text: String, topWords: Int): MessageScorer.Result {
        val code = rules.isCodeNotification(text)
        val outsideLink = !code && rules.isCodeWithOutsideLink(text)
        val p = scores(text).getValue("final")
        return MessageScorer.Result(
            probability = when {
                code -> minOf(p, FraudRules.CODE_NOTIFICATION_CAP)
                outsideLink -> maxOf(p, FraudRules.CODE_OUTSIDE_LINK_FLOOR)
                else -> p
            },
            suspiciousWords = charScorer.suspiciousWords(rules.prepare(text), topWords),
            codeNotification = code,
            warningLanguage = !code && !outsideLink && rules.hasWarningLanguage(text),
            codeOutsideLink = outsideLink,
        )
    }

    companion object {
        private const val FORMAT = "fraud_ensemble_v1"

        fun load(input: InputStream, rules: FraudRules): EnsembleScorer = EnsembleScorer(ModelFile.read(input), rules)

        private fun vocabulary(file: ModelFile, name: String) =
            Vocabulary(file.texts("$name.ngrams"), file.doubles("$name.idf"), file.doubles("$name.weight"))

        private fun sigmoid(z: Double): Double = 1.0 / (1.0 + exp(-z))

        /** fraud_model._logit: clipped so 0 and 1 never become infinite. */
        private fun logit(p: Double): Double {
            val q = p.coerceIn(1e-4, 1 - 1e-4)
            return ln(q / (1 - q))
        }

        /** scikit-learn's token_pattern (?u)\b\w\w+\b on lower-cased text:
         *  every run of word characters at least 2 long. */
        internal fun wordTokens(lower: String): List<String> {
            val out = ArrayList<String>()
            val cur = StringBuilder()
            var n = 0
            fun flush() { if (n >= 2) out.add(cur.toString()); cur.setLength(0); n = 0 }
            var i = 0
            while (i < lower.length) {
                val cp = lower.codePointAt(i)
                if (FraudRules.isWordChar(cp)) { cur.appendCodePoint(cp); n++ } else flush()
                i += Character.charCount(cp)
            }
            flush()
            return out
        }

        internal fun wordNgrams(tokens: List<String>, nMin: Int, nMax: Int): List<String> {
            val out = ArrayList<String>()
            for (n in nMin..minOf(nMax, tokens.size)) {
                for (i in 0..tokens.size - n) out.add(tokens.subList(i, i + n).joinToString(" "))
            }
            return out
        }
    }
}
