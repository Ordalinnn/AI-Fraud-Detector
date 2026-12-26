package kz.aifrauddetector

/**
 * The risk percentage as shown to people, by the rule of the website, the
 * extension and the phone page (fraud_logic.risk_percent, detector.js
 * riskPercent): a whole number, a tie goes to the even one as in Python, and
 * never above 99, because no model is certain. For display only: warnings,
 * settings and stored alerts use the probability itself.
 */
fun riskPercent(probability: Double): Int = minOf(99, Math.rint(probability * 100).toInt())
