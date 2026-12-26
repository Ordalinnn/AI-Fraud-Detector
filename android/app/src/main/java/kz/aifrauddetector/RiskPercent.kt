package kz.aifrauddetector

/**
 * The risk percentage as shown to people, by the rule of the website, the
 * extension and the phone page (fraud_logic.risk_percent, detector.js
 * riskPercent): a whole number, a tie goes to the even one as in Python, and
 * from 1 to 99, because no model is certain and "0%" would read as a
 * guarantee. For display only: warnings, settings and stored alerts use the
 * probability itself.
 */
fun riskPercent(probability: Double): Int = Math.rint(probability * 100).toInt().coerceIn(1, 99)
