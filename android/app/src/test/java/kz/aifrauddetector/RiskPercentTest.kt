package kz.aifrauddetector

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * The app must show the same whole percentage as the website, the extension
 * and the phone page. The expected texts are written by
 * fraud_logic.risk_percent (ensemble_golden.json); the extension's
 * ensemble.test.js checks its own function against the same ones.
 */
class RiskPercentTest {

    @Test
    fun theSitesPercentOnEveryGoldenText() {
        val want = JsonReader.strings(Golden.ensemble["pct"])
        val p = Golden.scores("final")
        assertEquals(want.size, p.size)
        val bad = want.indices.filter { riskPercent(p[it]).toString() != want[it] }
        assertEquals("${bad.size} differ, first: ${bad.take(8).map { p[it] }}", 0, bad.size)
    }

    @Test
    fun tiesAndBothLimitsAreTheSites() {
        for (row in JsonReader.list(Golden.ensemble["pct_probe"])) {
            val (p, want) = JsonReader.list(row)
            assertEquals("$p", want, riskPercent(p as Double).toString())
        }
        assertEquals(1, riskPercent(0.0)) // never 0: that would read as a guarantee
        assertEquals(1, riskPercent(0.005))
        assertEquals(2, riskPercent(0.015)) // half goes to the even number, as in Python
        assertEquals(2, riskPercent(0.025))
        assertEquals(99, riskPercent(0.995))
        assertEquals(99, riskPercent(1.0))
    }
}
