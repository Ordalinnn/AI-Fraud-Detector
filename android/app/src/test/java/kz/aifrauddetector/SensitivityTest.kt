package kz.aifrauddetector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

/** Which of its three verdicts the manual check shows (MainActivity.kt). */
class SensitivityTest {

    private fun verdict(s: Sensitivity, probability: Double, code: Boolean = false): String {
        val r = MessageScorer.Result(probability, emptyList(), codeNotification = code)
        assertFalse("$s $probability", s.warns(r) && s.cautions(r))
        return if (s.warns(r)) "fraud" else if (s.cautions(r)) "caution" else "safe"
    }

    @Test
    fun theMiddleVerdictStartsAt30PercentAndEndsAtTheThreshold() {
        for (s in Sensitivity.entries) {
            assertEquals("$s", "safe", verdict(s, Math.nextDown(0.3)))
            assertEquals("$s", "caution", verdict(s, 0.3))
            assertEquals("$s", "caution", verdict(s, Math.nextDown(s.threshold)))
            assertEquals("$s", "fraud", verdict(s, s.threshold))
        }
        // "Only obvious" gives no warning here, but it isn't "few signs" either
        assertEquals("caution", verdict(Sensitivity.LOW, 0.7))
    }

    @Test
    fun aRealCodeSmsNeverGetsTheMiddleVerdict() {
        for (s in Sensitivity.entries) for (p in listOf(0.3, FraudRules.CODE_NOTIFICATION_CAP, 0.9)) {
            assertEquals("$s $p", "safe", verdict(s, p, code = true))
        }
    }
}
