package kz.aifrauddetector

import java.io.InputStream

/**
 * Russian / Kazakh written in Latin letters -> Cyrillic
 * ("Vasha karta zablokirovana" -> "Ваша карта заблокирована",
 * "Sizdiñ kartañız buğattaldı" -> "Сіздің картаңыз бұғатталды").
 * English, links, @names and brand names stay as they are.
 *
 * Line-by-line port of translit.py (the steps are explained there). A
 * separate step that runs after TextNormalizer, as on the site and in the
 * browser extension. Every table and word list comes from
 * assets/translit.json, written from translit.py by
 * scripts/write_translit_js.py; TranslitTest checks the result against
 * translit_golden.json, written from the Python version.
 *
 * Works on UTF-16 indexes: every character these rules look for is in the
 * Basic Multilingual Plane, so an emoji (two chars) never matches one.
 */
class Translit private constructor(t: Map<String, Any?>) {

    /** Why a message is (not) converted: the counts behind the decision. */
    data class Analysis(
        val convert: Boolean, val lang: String, val words: Int, val hits: Int,
        val ru: Int, val kz: Int, val en: Int, val kz2021: Boolean,
    )

    private val ws = chars(t["whitespace"])
    private val apos = chars(t["apostrophes"])
    private val vowelsCyr = JsonReader.strings(t["vowels_cyr"]).toHashSet()
    private val kzCyr = chars(t["kz_cyr"])
    private val kzLatinMarks = chars(t["kz_latin_marks"])
    private val tlds = JsonReader.strings(t["tlds"])
    private val cyrKeyTable = table(t["cyr_key"])
    private val latFold = table(t["lat_fold"])
    private val single = table(t["single"])
    private val kzSingle = table(t["kz_single"])
    private val keySteps = mapOf(
        RU to steps(JsonReader.obj(t["key_steps"])[RU]),
        KZ to steps(JsonReader.obj(t["key_steps"])[KZ]),
    )
    private val kzAposKey = steps(t["kz_apostrophe_key"])
    private val ruSteps = steps(t["ru_steps"])
    private val kzSteps = steps(t["kz_steps"])
    private val enWords = JsonReader.strings(t["en_words"]).toHashSet()
    private val keepWords = JsonReader.strings(t["keep_words"]).toHashSet()
    private val minHits = JsonReader.num(t["min_hits"]).toInt()
    private val minShare = JsonReader.num(t["min_share"])
    private val ruLexicon = lexicon(JsonReader.strings(t["ru_words"]))
    private val kzLexicon = lexicon(JsonReader.strings(t["kz_words"]))

    // ---------- spelling-blind key ----------

    private fun postKey(key: String): String {
        val k = key.replace("sC", "S").replace("ts", "c")
        val out = StringBuilder(k.length)
        var last = -1
        var i = 0
        while (i < k.length) {
            val cp = k.codePointAt(i)
            if (cp != last) out.appendCodePoint(cp)
            last = cp
            i += Character.charCount(cp)
        }
        return out.toString()
    }

    private fun mapChars(s: String, table: Map<Char, String>): String {
        val out = StringBuilder(s.length)
        for (c in s) out.append(table[c] ?: c.toString())
        return out.toString()
    }

    private fun cyrKey(word: String): String = postKey(mapChars(word.lowercase(), cyrKeyTable))

    private fun replaceGreedy(s: String, steps: List<Pair<String, String>>): String {
        val out = StringBuilder(s.length)
        var i = 0
        while (i < s.length) {
            val hit = steps.firstOrNull { s.startsWith(it.first, i) }
            if (hit != null) {
                out.append(hit.second)
                i += hit.first.length
            } else {
                out.append(s[i])
                i += 1
            }
        }
        return out.toString()
    }

    private fun latinKey(word: String, lang: String): String {
        var w = word.lowercase()
        if (lang == KZ) w = replaceGreedy(w, kzAposKey)
        w = mapChars(w.filterNot { it in apos }, latFold)
        return postKey(replaceGreedy(w, keySteps.getValue(lang)))
    }

    private fun lexicon(words: List<String>): Map<String, String> {
        val out = HashMap<String, String>(words.size * 2)
        for (w in words) out.putIfAbsent(cyrKey(w), w) // the first word of a key wins
        return out
    }

    // ---------- letter-by-letter conversion ----------

    private fun convertLetters(w: String, lang: String, kz2021: Boolean): String {
        val steps = if (lang == KZ) kzSteps else ruSteps
        val one = if (lang == KZ) kzSingle else single
        val out = ArrayList<String>(w.length)
        var i = 0
        while (i < w.length) {
            val hit = steps.firstOrNull { w.startsWith(it.first, i) }
            if (hit != null) {
                out.add(hit.second)
                i += hit.first.length
                continue
            }
            val c = w[i]
            out.add(when {
                c in apos -> if (lang == KZ) "" else "ь"
                c == 'y' -> when {
                    lang == KZ -> if (kz2021) "й" else "ы"
                    out.isNotEmpty() && out.last() in vowelsCyr -> "й"
                    else -> "ы"
                }
                // это, экран, электронный
                c == 'e' && lang == RU && i == 0 && i + 1 < w.length && w[i + 1] in "tkl" -> "э"
                else -> one[c] ?: c.toString()
            })
            i += 1
        }
        return out.joinToString("")
    }

    private fun recase(src: String, out: String): String {
        val letters = src.filterNot { it in apos }
        if (letters.length > 1 && letters.all { Character.isUpperCase(it) }) return out.uppercase()
        if (letters.isNotEmpty() && Character.isUpperCase(letters[0]) && out.isNotEmpty()) {
            return out.substring(0, 1).uppercase() + out.substring(1)
        }
        return out
    }

    private fun convertWord(w: String, lang: String, kz2021: Boolean): String {
        val low = w.lowercase()
        val order = if (lang == KZ) listOf(kzLexicon to KZ, ruLexicon to RU) else listOf(ruLexicon to RU, kzLexicon to KZ)
        for ((lexicon, keyLang) in order) {
            lexicon[latinKey(low, keyLang)]?.let { return recase(w, it) }
        }
        return recase(w, convertLetters(low, lang, kz2021))
    }

    // ---------- tokens ----------

    /** A link, address, e-mail or @name: never converted. */
    private fun protectedChunk(chunk: String): Boolean {
        val low = chunk.lowercase()
        if ("://" in low || low.startsWith("www.") || '@' in low || ('.' in low && '/' in low)) return true
        for (k in 1 until low.length - 1) {
            if (low[k] != '.' || !isAsciiAlnum(low[k - 1])) continue
            for (tld in tlds) {
                val end = k + 1 + tld.length
                if (low.startsWith(tld, k + 1) && (end >= low.length || !isAsciiAlnum(low[end]))) return true
            }
        }
        return false
    }

    /** Latin words outside protected chunks. An apostrophe right after a
     *  letter belongs to the word ("den'gi", "pozvonit'"). */
    private fun words(text: String): List<IntRange> {
        val out = ArrayList<IntRange>()
        val n = text.length
        var i = 0
        while (i < n) {
            if (text[i] in ws) { i += 1; continue }
            var j = i
            while (j < n && text[j] !in ws) j += 1
            if (!protectedChunk(text.substring(i, j))) {
                var k = i
                while (k < j) {
                    if (isLatin(text[k])) {
                        val s = k
                        while (k < j && (isLatin(text[k]) || (text[k] in apos && k > s))) k += 1
                        out.add(s until k)
                    } else {
                        k += 1
                    }
                }
            }
            i = j
        }
        return out
    }

    private fun bare(word: String): String = word.lowercase().filterNot { it in apos }

    fun analyse(text: String): Analysis {
        var counted = 0
        var hits = 0
        var ru = 0
        var kz = 0
        var en = 0
        for (span in words(text)) {
            val w = text.substring(span)
            val b = bare(w)
            if (b.codePointCount(0, b.length) < 3 || b in keepWords) continue
            counted += 1
            val low = w.lowercase().replace('\u2019', '\'').replace('\u02bc', '\'').replace('`', '\'')
            if (low in enWords || b in enWords) { en += 1; continue }
            val r = latinKey(w, RU) in ruLexicon
            val k = latinKey(w, KZ) in kzLexicon
            if (r || k) {
                hits += 1
                if (r) ru += 1
                if (k) kz += 1
            }
        }
        val kzMarks = text.any { it in kzLatinMarks || it in kzCyr }
        val lang = if (kz > ru || (kzMarks && kz >= ru)) KZ else RU
        return Analysis(
            convert = hits >= minHits && hits >= minShare * counted && hits > en,
            lang = lang, words = counted, hits = hits, ru = ru, kz = kz, en = en,
            kz2021 = lang == KZ && text.any { it in kzLatinMarks },
        )
    }

    /** The message with its Latin words in Cyrillic if it is Russian or
     *  Kazakh written in Latin letters; otherwise the message unchanged. */
    fun detransliterate(text: String): String {
        val a = analyse(text)
        if (!a.convert) return text
        val out = StringBuilder(text.length)
        var last = 0
        for (span in words(text)) {
            val w = text.substring(span)
            out.append(text, last, span.first)
            out.append(if (bare(w) in keepWords) w else convertWord(w, a.lang, a.kz2021))
            last = span.last + 1
        }
        out.append(text, last, text.length)
        return out.toString()
    }

    companion object {
        private const val RU = "ru"
        private const val KZ = "kz"

        fun parse(json: String): Translit = Translit(JsonReader.obj(JsonReader.parse(json)))
        fun load(input: InputStream): Translit = Translit(JsonReader.obj(JsonReader.parse(input)))

        // same as text_normalize._is_latin / TextNormalizer
        private fun isLatin(c: Char): Boolean {
            val o = c.code
            return o in 0x41..0x5A || o in 0x61..0x7A || (o in 0xC0..0x24F && o != 0xD7 && o != 0xF7)
        }

        private fun isAsciiAlnum(c: Char): Boolean = c in '0'..'9' || c in 'a'..'z' || c in 'A'..'Z'

        private fun chars(v: Any?): Set<Char> = JsonReader.strings(v).map { require(it.length == 1); it[0] }.toHashSet()

        private fun table(v: Any?): Map<Char, String> =
            JsonReader.obj(v).entries.associate { (k, x) -> require(k.length == 1); k[0] to (x as String) }

        private fun steps(v: Any?): List<Pair<String, String>> =
            JsonReader.list(v).map { JsonReader.strings(it).let { p -> p[0] to p[1] } }
    }
}
