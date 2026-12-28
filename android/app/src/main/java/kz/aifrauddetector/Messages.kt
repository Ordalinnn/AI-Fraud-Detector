package kz.aifrauddetector

/**
 * Pure (Android-free, unit-testable) helpers for turning notification text
 * into the messages worth checking.
 */
object Messages {

    /** Messaging apps watched, grouped as shown on the settings screen. */
    val APP_GROUPS: Map<String, Set<String>> = linkedMapOf(
        "whatsapp" to setOf("com.whatsapp", "com.whatsapp.w4b"),
        "telegram" to setOf("org.telegram.messenger", "org.telegram.messenger.web", "org.thunderdog.challegram",
            "org.telegram.plus"),
        "sms" to setOf("com.google.android.apps.messaging", "com.samsung.android.messaging", "com.android.mms",
            "com.android.messaging", "com.huawei.message", "com.oneplus.mms", "com.miui.sms"),
        "other" to setOf("com.viber.voip", "com.instagram.android", "com.facebook.orca",
            "org.thoughtcrime.securesms", "com.imo.android.imoim"),
    )

    fun groupOf(packageName: String): String? =
        APP_GROUPS.entries.firstOrNull { packageName in it.value }?.key

    /** Messages shorter than this carry too little text to judge. */
    const val MIN_CHARS = 12

    // "3 new messages", "2 новых сообщения" etc. - app summaries, not messages.
    private val SUMMARY = Regex(
        """^\s*\d+\s+(new\s+messages?|новы[хе]?\s+сообщени[йяе]|жаңа\s+хабарлама).*""",
        RegexOption.IGNORE_CASE,
    )

    fun isWorthChecking(text: String): Boolean {
        val t = text.trim()
        return t.length >= MIN_CHARS && !SUMMARY.matches(t)
    }

    /** A text from a notification and when that message was sent (ms), 0 if
     *  the app does not say. */
    class Message(val text: CharSequence?, val time: Long = 0)

    /** The same text no more than this much later is taken for the same message. */
    private const val SAME_MESSAGE_MS = 5_000

    /**
     * Messaging apps re-post the whole conversation in every notification
     * (MessagingStyle). Remembers which texts were already checked so each
     * message is scored - and warned about - only once. The same text sent
     * again later is a new message.
     */
    class SeenCache(private val capacity: Int = 500) {
        // app and text -> the time of its newest message, 0 if not known
        private val seen = object : LinkedHashMap<String, Long>(capacity, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Long>?) = size > capacity
        }

        @Synchronized
        fun firstTime(packageName: String, text: String, time: Long = 0): Boolean {
            val key = packageName + "\u0000" + text.trim()
            val last = seen[key]
            seen[key] = maxOf(last ?: 0L, time)
            return last == null || (last > 0 && time > last + SAME_MESSAGE_MS)
        }
    }

    /** New, checkable texts among a notification's messages, in order, each once. */
    fun newTexts(packageName: String, candidates: List<Message>, cache: SeenCache): List<String> =
        candidates.groupBy({ it.text?.toString()?.trim() ?: "" }, { it.time })
            .filter { (text, times) -> isWorthChecking(text) && cache.firstTime(packageName, text, times.max()) }
            .keys.toList()
}
