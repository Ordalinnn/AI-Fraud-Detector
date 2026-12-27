package kz.aifrauddetector

/** The risk of one message and why - what the app asks of a model. */
interface MessageScorer {
    fun analyze(text: String, topWords: Int = 3): Result

    /** [codeNotification]: reads like a real one-time-code SMS (the score is
     *  capped); [warningLanguage]: names fraud and says what not to do, as a
     *  police warning - or a scam copying one - does; [codeOutsideLink]: a
     *  code SMS with an address outside the official list (at least 0.4). */
    data class Result(
        val probability: Double,
        val suspiciousWords: List<String>,
        val codeNotification: Boolean = false,
        val warningLanguage: Boolean = false,
        val codeOutsideLink: Boolean = false,
    )
}
