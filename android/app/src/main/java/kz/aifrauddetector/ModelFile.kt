package kz.aifrauddetector

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * assets/ensemble_model.bin, written by scripts/build_android_model.py: a
 * short JSON header and, after it, the model's long lists as raw bytes, each
 * read in one piece. On an Android emulator the app was ready in 2.7 s; with
 * the same numbers as 4.9 MB of JSON, read character by character, in 11.2 s.
 *
 * Pure Kotlin, no Android classes: runs in JVM unit tests unchanged.
 */
internal class ModelFile private constructor(private val data: ByteArray) {

    private val body: Int // where the lists begin
    val header: Map<String, Any?>
    private val lists: Map<String, Any?>

    init {
        val headerSize = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).getInt()
        body = 4 + headerSize
        header = JsonReader.obj(JsonReader.parse(String(data, 4, headerSize, Charsets.UTF_8)))
        lists = JsonReader.obj(header["lists"])
    }

    /** The bytes of one list; fails if they are not all in the file. */
    private fun list(name: String, type: String, itemSize: Int): ByteBuffer {
        val (t, start, count) = JsonReader.list(lists[name])
        require(t == type) { "$name: expected $type, found $t" }
        return ByteBuffer.wrap(data, body + JsonReader.num(start).toInt(), JsonReader.num(count).toInt() * itemSize)
            .order(ByteOrder.LITTLE_ENDIAN)
    }

    fun doubles(name: String): DoubleArray =
        list(name, "f64", 8).asDoubleBuffer().let { b -> DoubleArray(b.remaining()).also { b.get(it) } }

    fun ints(name: String): IntArray =
        list(name, "i32", 4).asIntBuffer().let { b -> IntArray(b.remaining()).also { b.get(it) } }

    fun bytes(name: String): ByteArray =
        list(name, "i8", 1).let { b -> ByteArray(b.remaining()).also { b.get(it) } }

    /** One text per line. Java's own split: it is compiled code on a phone. */
    fun texts(name: String): Array<String> =
        list(name, "utf8", 1).let { b -> LINE_END.split(String(data, b.position(), b.remaining(), Charsets.UTF_8)) }

    companion object {
        private val LINE_END = "\n".toPattern()

        fun read(input: InputStream) = ModelFile(input.readBytes())
    }
}
