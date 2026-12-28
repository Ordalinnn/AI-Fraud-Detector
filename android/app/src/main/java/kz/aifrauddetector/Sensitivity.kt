package kz.aifrauddetector

/**
 * Warning thresholds. Measured for the app's full model by
 * scripts/eval_android_model.py (reports/android_model/results.json):
 *            scams caught,       false alarms on 2,242
 *            jury test (130)     real ordinary SMS
 *   0.35     124 (95 %)          16  (~7 in 1,000)
 *   0.5      123 (95 %)           8  (~4 in 1,000)
 *   0.8      108 (83 %)           4  (~2 in 1,000)
 */
enum class Sensitivity(val threshold: Double) {
    HIGH(0.35),
    NORMAL(0.5),
    LOW(0.8);

    /** Whether to warn about a message. A real one-time-code SMS gets no
     *  warning at any setting. */
    fun warns(r: MessageScorer.Result): Boolean = r.probability >= threshold && !r.codeNotification

    /** The middle verdict of the manual check: no warning, but too much for
     *  "few signs of fraud". A real one-time-code SMS keeps its own note. */
    fun cautions(r: MessageScorer.Result): Boolean =
        r.probability >= CAUTION_FROM && !warns(r) && !r.codeNotification

    companion object {
        /** Where the site's yellow level starts (fraud_logic.risk_level at its
         *  default threshold). The same at every setting: 0.6 of the
         *  threshold, as there, would leave 40 % green at LOW. */
        const val CAUTION_FROM = 0.3

        fun fromName(name: String?): Sensitivity = entries.firstOrNull { it.name == name } ?: NORMAL
    }
}
