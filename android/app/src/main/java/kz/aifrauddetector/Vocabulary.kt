package kz.aifrauddetector

/**
 * The n-grams a model knows, with two numbers for each: idf and weight. The
 * list is sorted, so an n-gram is found by binary search and there is no
 * table to build when the model loads.
 */
internal class Vocabulary(private val ngrams: Array<String>, val idf: DoubleArray, val weight: DoubleArray) {

    val size = ngrams.size

    init {
        require(size > 0 && idf.size == size && weight.size == size) { "bad vocabulary: $size, ${idf.size}, ${weight.size}" }
    }

    /** The n-gram's place in the lists; negative if the model doesn't know it. */
    fun find(ngram: String): Int = ngrams.binarySearch(ngram)

    /** How often each known n-gram occurs: place -> count, first seen first. */
    fun count(found: List<String>): Map<Int, Int> {
        val counts = LinkedHashMap<Int, Int>()
        for (g in found) {
            val i = find(g)
            if (i >= 0) counts[i] = (counts[i] ?: 0) + 1
        }
        return counts
    }
}
