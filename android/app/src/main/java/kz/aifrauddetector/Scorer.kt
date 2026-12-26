package kz.aifrauddetector

import android.content.Context
import android.util.Log
import java.io.InputStream
import kotlin.concurrent.thread

/**
 * One model per process: the website's full model with the Latin-letter
 * step (EnsembleScorer.kt). If it can't be used on this phone (too little
 * memory, a damaged file), the light character model takes its place, so
 * messages are checked either way.
 */
object Scorer {
    private const val TAG = "Scorer"
    @Volatile private var instance: MessageScorer? = null

    fun get(context: Context): MessageScorer = instance ?: synchronized(this) {
        instance ?: context.applicationContext.assets.let { a -> load { a.open(it) } }.also { instance = it }
    }

    /** Loads the model in the background, so that the first message or
     *  button press doesn't wait for it. A failure here is not the end: get()
     *  tries again when a message needs checking. */
    fun warmUp(context: Context) {
        val app = context.applicationContext
        if (instance == null) thread(name = "model", isDaemon = true) { runCatching { get(app) } }
    }

    internal fun load(open: (String) -> InputStream): MessageScorer {
        val start = System.nanoTime()
        try {
            val full = loadFull(open)
            // ci/emulator_smoke.sh looks for this line
            Log.i(TAG, "model: full, loaded in ${(System.nanoTime() - start) / 1_000_000} ms")
            return full
        } catch (e: Throwable) { // OutOfMemoryError is not an Exception
            Log.w(TAG, "model: light, the full one can't be used here", e)
            // Only for the words shown: without this list the check still works.
            val commonWords = runCatching { open("rules.json").use { FraudRules.loadCommonWords(it) } }.getOrDefault(emptySet<String>())
            return open("char_model.tsv").use { FraudScorer.load(it, commonWords) }
        }
    }

    private fun loadFull(open: (String) -> InputStream): MessageScorer {
        val translit = open("translit.json").use { Translit.load(it) }
        val rules = open("rules.json").use { FraudRules.load(it, translit) }
        val model = open("ensemble_model.bin").use { EnsembleScorer.load(it, rules) }
        // Two clear-cut messages run every step once. If this phone can't
        // run one of them, it shows now and not at the first real message.
        check(model.analyze("Vasha karta zablokirovana, nazovite kod iz SMS").probability > 0.5 &&
            model.analyze("Привет, как дела?").probability < 0.5) { "self-test failed" }
        return model
    }
}
