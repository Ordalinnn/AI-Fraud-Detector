package kz.aifrauddetector

import java.io.InputStream

/**
 * A small JSON reader for the word lists, the tables and the header of the
 * model file, so the app keeps having no libraries at all. Pure Kotlin: the
 * same code runs in JVM unit tests (Android's org.json is only a stub there).
 *
 * Objects become LinkedHashMap (key order kept), arrays that hold only
 * numbers become DoubleArray, other arrays become List. Numbers are read
 * exactly like Python's float() and JavaScript's JSON.parse: the nearest
 * double.
 */
class JsonReader private constructor(private val s: String) {

    private var i = 0

    private fun fail(what: String): Nothing = throw IllegalArgumentException("JSON: $what at $i")

    private fun skipSpace() {
        while (i < s.length) {
            val c = s[i]
            if (c != ' ' && c != '\n' && c != '\r' && c != '\t') return
            i++
        }
    }

    private fun value(): Any? {
        if (i >= s.length) fail("unexpected end")
        val c = s[i]
        return when {
            c == '{' -> obj()
            c == '[' -> array()
            c == '"' -> string()
            c == '-' || c in '0'..'9' -> number()
            s.startsWith("true", i) -> { i += 4; true }
            s.startsWith("false", i) -> { i += 5; false }
            s.startsWith("null", i) -> { i += 4; null }
            else -> fail("unexpected '$c'")
        }
    }

    private fun obj(): Map<String, Any?> {
        i++ // {
        val out = LinkedHashMap<String, Any?>()
        skipSpace()
        if (i < s.length && s[i] == '}') { i++; return out }
        while (true) {
            skipSpace()
            if (i >= s.length || s[i] != '"') fail("expected a key")
            val key = string()
            skipSpace()
            if (i >= s.length || s[i] != ':') fail("expected ':'")
            i++
            skipSpace()
            out[key] = value()
            skipSpace()
            if (i >= s.length) fail("unexpected end")
            when (s[i++]) {
                ',' -> continue
                '}' -> return out
                else -> { i--; fail("expected ',' or '}'") }
            }
        }
    }

    private fun array(): Any {
        i++ // [
        skipSpace()
        if (i < s.length && s[i] == ']') { i++; return emptyList<Any?>() }
        // numbers go straight into a DoubleArray that grows as needed
        var nums = DoubleArray(8)
        var n = 0
        var items: ArrayList<Any?>? = null
        while (true) {
            skipSpace()
            val v = value()
            if (items == null && v is Double) {
                if (n == nums.size) nums = nums.copyOf(n * 2)
                nums[n++] = v
            } else {
                val list = items ?: ArrayList<Any?>(maxOf(16, n * 2)).also { l -> for (k in 0 until n) l.add(nums[k]); items = l }
                list.add(v)
            }
            skipSpace()
            if (i >= s.length) fail("unexpected end")
            when (s[i++]) {
                ',' -> continue
                ']' -> return items ?: nums.copyOf(n)
                else -> { i--; fail("expected ',' or ']'") }
            }
        }
    }

    private fun number(): Double {
        val start = i
        if (s[i] == '-') i++
        var whole = true
        while (i < s.length) {
            val c = s[i]
            if (c in '0'..'9') { i++; continue }
            if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') { whole = false; i++; continue }
            break
        }
        // whole numbers below 2^53 fit a double exactly
        if (whole && i - start <= 15) return s.substring(start, i).toLong().toDouble()
        return s.substring(start, i).toDouble()
    }

    private fun string(): String {
        i++ // opening quote
        var sb: StringBuilder? = null
        var runStart = i
        while (true) {
            if (i >= s.length) fail("unfinished string")
            val c = s[i]
            if (c == '"') {
                val out = if (sb == null) s.substring(runStart, i) else sb.append(s, runStart, i).toString()
                i++
                return out
            }
            if (c != '\\') { i++; continue }
            val b = sb ?: StringBuilder().also { sb = it }
            b.append(s, runStart, i)
            if (i + 1 >= s.length) fail("unfinished string")
            when (val e = s[i + 1]) {
                '"', '\\', '/' -> b.append(e)
                'b' -> b.append('\b')
                'f' -> b.append('\u000C')
                'n' -> b.append('\n')
                'r' -> b.append('\r')
                't' -> b.append('\t')
                'u' -> {
                    if (i + 6 > s.length) fail("bad \\u escape")
                    b.append(s.substring(i + 2, i + 6).toInt(16).toChar())
                    i += 4
                }
                else -> fail("bad escape")
            }
            i += 2
            runStart = i
        }
    }

    companion object {
        fun parse(text: String): Any? {
            val r = JsonReader(text)
            r.skipSpace()
            val v = r.value()
            r.skipSpace()
            if (r.i != text.length) r.fail("extra text")
            return v
        }

        fun parse(input: InputStream): Any? = parse(input.readBytes().toString(Charsets.UTF_8))

        // ---------- typed access to parsed values ----------

        @Suppress("UNCHECKED_CAST")
        fun obj(v: Any?): Map<String, Any?> = v as? Map<String, Any?> ?: throw IllegalArgumentException("not an object")

        fun list(v: Any?): List<Any?> = v as? List<Any?> ?: throw IllegalArgumentException("not a list")

        fun strings(v: Any?): List<String> = list(v).map { it as String }

        fun doubles(v: Any?): DoubleArray = when (v) {
            is DoubleArray -> v
            is List<*> -> if (v.isEmpty()) DoubleArray(0) else throw IllegalArgumentException("not numbers")
            else -> throw IllegalArgumentException("not numbers")
        }

        fun ints(v: Any?): IntArray = doubles(v).let { d -> IntArray(d.size) { d[it].toInt() } }

        fun num(v: Any?): Double = v as? Double ?: throw IllegalArgumentException("not a number")
    }
}
