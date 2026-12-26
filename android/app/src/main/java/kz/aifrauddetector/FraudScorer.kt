package kz.aifrauddetector

import java.io.BufferedReader
import java.io.InputStream
import java.io.InputStreamReader
import java.util.TreeMap
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Character n-grams + logistic regression. Used twice:
 *  - on its own as the app's light fallback model (assets/char_model.tsv,
 *    exported by scripts/export_mobile_model.py), if the full model cannot
 *    be loaded;
 *  - as the "char" member of the full model (EnsembleScorer.kt).
 *
 * This is a line-by-line port of `reference_proba` in that script, which in
 * turn is checked against scikit-learn to 1e-9; FraudScorerTest checks this
 * class against probabilities computed by scikit-learn (golden.tsv). Text is
 * handled as Unicode code points, like Python strings, so emoji and other
 * characters outside the BMP give the same n-grams as on the server.
 *
 * Pure Kotlin, no Android classes: runs in JVM unit tests unchanged.
 */
class FraudScorer internal constructor(
    private val vocabulary: Vocabulary,
    private val intercept: Double,
    private val nMin: Int,
    private val nMax: Int,
    /** Model trained on de-disguised text (text_normalize.py): undo the
     *  same disguises here ("к0д", Latin look-alikes, "к о д ы"). */
    private val normalize: Boolean,
    /** Greetings and function words (FraudRules.commonWords): "suspicious
     *  word: hello" explains nothing, so they are not shown. The probability
     *  does not use this list. */
    private val commonWords: Set<String> = emptySet(),
) : MessageScorer {

    private fun prepare(text: String) = if (normalize) TextNormalizer.normalize(text) else text

    fun probability(text: String): Double {
        var dot = 0.0
        var sq = 0.0
        for ((i, c) in vocabulary.count(ngrams(prepare(text)))) {
            val w = (1.0 + ln(c.toDouble())) * vocabulary.idf[i]
            dot += w * vocabulary.weight[i]
            sq += w * w
        }
        val z = intercept + if (sq > 0) dot / sqrt(sq) else 0.0
        return 1.0 / (1.0 + exp(-z))
    }

    override fun analyze(text: String, topWords: Int): MessageScorer.Result =
        MessageScorer.Result(probability(text), suspiciousWords(prepare(text), topWords))

    /** The words of an already prepared text that pushed the score up the
     *  most - a simple, honest explanation: each word's n-grams' weights
     *  summed. Punctuation stuck to a word ("заблокирована,") is dropped, and
     *  so are the common words; the next ones take their place. */
    fun suspiciousWords(prepared: String, count: Int): List<String> {
        val scored = words(prepared).distinct().map { word ->
            word to wordNgrams(word).map(vocabulary::find).filter { it >= 0 }
                .sumOf { vocabulary.idf[it] * vocabulary.weight[it] }
        }
        return scored.filter { it.second > 0 }.sortedByDescending { it.second }
            .map { (w, _) -> w.replace(EDGE_PUNCTUATION, "").ifEmpty { w } }.distinct()
            .filter { it !in commonWords }.take(count)
    }

    // ---------- tokenisation identical to scikit-learn's char_wb ----------

    private fun words(text: String): List<String> {
        val out = ArrayList<String>()
        val cur = StringBuilder()
        val lower = text.lowercase() // Python's str.lower(), final sigma and İ included
        var i = 0
        while (i < lower.length) {
            val cp = lower.codePointAt(i)
            if (isPyWhitespace(cp)) {
                if (cur.isNotEmpty()) { out.add(cur.toString()); cur.setLength(0) }
            } else {
                cur.appendCodePoint(cp)
            }
            i += Character.charCount(cp)
        }
        if (cur.isNotEmpty()) out.add(cur.toString())
        return out
    }

    private fun wordNgrams(word: String): List<String> {
        val cps = (" $word ").codePoints().toArray()
        val out = ArrayList<String>()
        for (n in nMin..nMax) {
            var offset = 0
            out.add(slice(cps, offset, n))
            while (offset + n < cps.size) {
                offset += 1
                out.add(slice(cps, offset, n))
            }
            if (offset == 0) break // word shorter than n: counted once
        }
        return out
    }

    fun ngrams(text: String): List<String> = words(text).flatMap { wordNgrams(it) }

    private fun slice(cps: IntArray, from: Int, n: Int): String {
        val end = minOf(from + n, cps.size)
        return String(cps, from, end - from)
    }

    companion object {
        private val EDGE_PUNCTUATION = Regex("^[\\p{P}\\p{S}]+|[\\p{P}\\p{S}]+$")

        /** Python's str.split() whitespace (see PY_WHITESPACE in the export script). */
        fun isPyWhitespace(cp: Int): Boolean = when (cp) {
            0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x85, 0xA0, 0x1680,
            0x2028, 0x2029, 0x202F, 0x205F, 0x3000 -> true
            in 0x2000..0x200A -> true
            else -> false
        }

        fun load(input: InputStream, commonWords: Set<String> = emptySet()): FraudScorer {
            val weights = TreeMap<String, DoubleArray>() // n-gram -> [idf, coefficient], sorted for Vocabulary
            var intercept = 0.0
            var nMin = 2
            var nMax = 5
            var normalize = false
            BufferedReader(InputStreamReader(input, Charsets.UTF_8)).useLines { lines ->
                for (line in lines) {
                    // Comments never contain a tab; every model line does (an n-gram
                    // itself may start with "# ", e.g. from the word "c#").
                    if (line.isEmpty() || (line.startsWith("#") && '\t' !in line)) continue
                    val parts = line.split('\t')
                    when {
                        parts[0] == "intercept" && parts.size == 2 -> intercept = parts[1].toDouble()
                        parts[0] == "normalize" && parts.size == 2 -> normalize = parts[1] == "text_normalize_v1"
                        parts[0] == "ngram_range" && parts.size == 3 -> {
                            nMin = parts[1].toInt(); nMax = parts[2].toInt()
                        }
                        parts.size == 3 -> weights[parts[0]] = doubleArrayOf(parts[1].toDouble(), parts[2].toDouble())
                        else -> error("bad model line: $line")
                    }
                }
            }
            val rows = weights.values.toList()
            val vocabulary = Vocabulary(weights.keys.toTypedArray(),
                DoubleArray(rows.size) { rows[it][0] }, DoubleArray(rows.size) { rows[it][1] })
            return FraudScorer(vocabulary, intercept, nMin, nMax, normalize, commonWords)
        }
    }
}
