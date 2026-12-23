package kz.aifrauddetector

import java.io.File

/**
 * Golden files written from the website's Python code, shared by the tests
 * of the full model. ensemble_golden.json (scripts/export_extension_model.py)
 * is the browser extension's: 5,000+ texts with the 25 rule features, every
 * model's probability and the final one.
 */
object Golden {
    val ensemble: Map<String, Any?> by lazy { read("../../browser-extension/tests/ensemble_golden.json") }
    val texts: List<String> by lazy { JsonReader.strings(ensemble["texts"]) }
    val featureNames: List<String> by lazy { JsonReader.strings(ensemble["features"]) }
    /** What fraud_logic's code-SMS and warning checks say (scripts/build_android_model.py). */
    val checks: Map<String, Any?> by lazy { read("src/test/resources/rules_golden.json") }

    val translit: Translit by lazy { File("src/main/assets/translit.json").inputStream().use { Translit.load(it) } }
    val rules: FraudRules by lazy { File("src/main/assets/rules.json").inputStream().use { FraudRules.load(it, translit) } }

    fun scores(name: String): DoubleArray = JsonReader.doubles(JsonReader.obj(ensemble["scores"])[name])

    private fun read(path: String): Map<String, Any?> =
        File(path).inputStream().use { JsonReader.obj(JsonReader.parse(it)) }
}
