package kz.aifrauddetector

import java.io.InputStream
import java.math.BigDecimal
import java.math.RoundingMode

/**
 * The website's hand-written rules (fraud_logic.py): the 25 features the
 * LR / RF / GB models read, the rule boost, and the two checks that change
 * or explain a result (a real one-time-code SMS, warning language).
 *
 * Line-by-line port of fraud_logic.extract_features / rule_boost /
 * is_code_notification / is_code_with_outside_link / has_warning_language. Word lists, brands and
 * domains come from assets/rules.json, written from fraud_logic.py by
 * scripts/build_android_model.py; the patterns are written out here. The same
 * file holds the extension's list of words never shown as suspicious.
 * RulesTest checks features, boost and both checks against what the Python
 * version says on 5,000+ texts.
 *
 * Python's regular expressions are Unicode-aware (\b, \w, \s, \d see
 * Cyrillic, any space and any digit); Android's and the JVM's engines
 * disagree on what those short names mean, so every pattern spells its
 * character classes out.
 */
class FraudRules private constructor(r: Map<String, Any?>, private val translit: Translit?) {

    /** Feature values by their Python names, plus the domains found. */
    class Features(private val values: Map<String, Double>, val domains: List<String>) {
        operator fun get(name: String): Double = values[name] ?: throw IllegalArgumentException("unknown feature $name")
        fun on(name: String): Boolean = get(name) != 0.0
        fun vector(names: List<String>): DoubleArray = DoubleArray(names.size) { get(names[it]) }
        val names: Set<String> get() = values.keys
    }

    private val urgent = lowered(r["urgent_words"])
    private val secret = lowered(r["secret_words"])
    private val money = lowered(r["money_words"])
    private val loan = lowered(r["loan_words"])
    private val voteLink = lowered(r["vote_link_words"])
    private val threat = lowered(r["threat_words"])
    private val identity = lowered(r["identity_words"])
    private val reward = lowered(r["reward_words"])
    private val pressure = lowered(r["pressure_phrases"])
    private val verification = lowered(r["verification_service_words"])
    private val suspiciousDomainWords = JsonReader.strings(r["suspicious_domain_words"])
    private val suspiciousZones = JsonReader.strings(r["suspicious_zones"])
    private val knownBrands = JsonReader.strings(r["known_brands"])
    private val officialSmsDomains = JsonReader.strings(r["official_sms_domains"])
    private val confusables: Map<Int, Int> = JsonReader.obj(r["confusables"]).entries.associate { (k, v) ->
        k.codePointAt(0) to (v as String).codePointAt(0)
    }

    /** Greetings, pronouns, prepositions and the like, not shown as
     *  suspicious words. No feature and no probability uses this list. */
    val commonWords: Set<String> = commonWordsIn(r)

    /** What the rules and the text models read: the message with disguises
     *  undone and Latin-letter Russian/Kazakh back in Cyrillic. */
    fun prepare(text: String): String {
        val t = TextNormalizer.normalize(text)
        return translit?.detransliterate(t) ?: t
    }

    // ---------- links and domains ----------

    private fun extractUrls(textLower: String): List<String> = URL.findAll(textLower).map { it.value }.toList()

    /** Domains written as plain text ("check-tech-base.ru"); full links are
     *  masked out first so they are not counted twice. */
    private fun extractBareDomains(textLower: String, urls: List<String>): List<String> {
        var masked = textLower
        for (u in urls) masked = masked.replace(u, " ")
        return BARE_DOMAIN.findAll(masked).map { it.value }.toList()
    }

    private fun getDomain(url: String): String {
        var u = url
        if (u.startsWith("https://")) u = u.substring(8) else if (u.startsWith("http://")) u = u.substring(7)
        u = u.removePrefix("www.")
        return u.substringBefore('/').substringBefore(':').trimEnd { it in ".,;:!?)\"'\u00bb\u201d" }
    }

    private fun deconfuse(domain: String): String {
        val sb = StringBuilder(domain.length)
        eachCodePoint(domain) { sb.appendCodePoint(confusables[it] ?: it) }
        return sb.toString()
    }

    /** The brand a domain pretends to be, or null (its real domain included). */
    fun brandImpersonation(domain: String): String? {
        if (knownBrands.any { domain == it || domain.endsWith(".$it") }) return null
        val normalized = deconfuse(domain)
        for (brand in knownBrands) {
            val core = brand.substringBefore('.')
            if (core in normalized) return brand
            if (core.length >= 5) {
                for (token in normalized.split(NOT_ASCII_WORD)) {
                    if (token.length >= 4 && levenshtein(token, core) == 1) return brand
                }
            }
        }
        return null
    }

    // ---------- features ----------

    private fun countMatches(textLower: String, words: List<String>): Double =
        words.count { hasWordStart(textLower, it) }.toDouble()

    fun features(text: String): Features {
        val textLower = text.lowercase()
        // Everything is counted in the cleaned text EXCEPT links and domains,
        // which are read from the ORIGINAL, so "kаspi.kz" with a Cyrillic
        // "а" still raises the look-alike domain flag.
        val norm = prepare(text)
        val normLower = norm.lowercase()
        val urls = extractUrls(textLower)
        val bareDomains = extractBareDomains(textLower, urls)
        val domains = urls.map(::getDomain) + bareDomains
        val linkCount = domains.size

        var suspiciousDomain = 0.0
        var longDomain = 0.0
        var suspiciousZone = 0.0
        var digitDomain = 0.0
        var brandFlag = 0.0
        var homoglyphDomain = 0.0
        for (d in domains) {
            if (suspiciousDomainWords.any { it in d }) suspiciousDomain = 1.0
            if (codePointCount(d) > 20) longDomain = 1.0
            if (suspiciousZones.any { d.endsWith(it) }) suspiciousZone = 1.0
            if (countDigits(d) > 0) digitDomain = 1.0
            if (brandImpersonation(d) != null) brandFlag = 1.0
            if (d.any { it.code > 0x7F }) homoglyphDomain = 1.0
        }

        val words = pySplit(normLower)
        val avgWordLength = if (words.isEmpty()) 0.0 else pyRound2(words.sumOf { codePointCount(it) }.toDouble() / words.size)
        val urgentCount = countMatches(normLower, urgent)
        val threatCount = countMatches(normLower, threat)
        var uppercase = 0
        eachCodePoint(norm) { if (Character.isUpperCase(it)) uppercase++ }

        return Features(linkedMapOf(
            "has_link" to if (linkCount > 0) 1.0 else 0.0,
            "urgent_count" to urgentCount,
            "secret_count" to countMatches(normLower, secret),
            "money_count" to countMatches(normLower, money),
            "loan_count" to countMatches(normLower, loan),
            "vote_link_count" to countMatches(normLower, voteLink),
            "threat_count" to threatCount,
            "identity_count" to countMatches(normLower, identity),
            "reward_count" to countMatches(normLower, reward),
            "pressure_count" to countMatches(normLower, pressure),
            "verification_count" to countMatches(normLower, verification),
            "suspicious_domain" to suspiciousDomain,
            "long_domain" to longDomain,
            "suspicious_zone" to suspiciousZone,
            "digit_domain" to digitDomain,
            "brand_flag" to brandFlag,
            "homoglyph_domain" to homoglyphDomain,
            "digit_count" to countDigits(normLower).toDouble(),
            "exclamation_count" to normLower.count { it == '!' }.toDouble(),
            "uppercase_count" to uppercase.toDouble(),
            "text_length" to codePointCount(norm).toDouble(),
            "word_count" to words.size.toDouble(),
            "avg_word_length" to avgWordLength,
            "url_count" to linkCount.toDouble(),
            "has_multiple_warnings" to if (urgentCount > 0 && threatCount > 0) 1.0 else 0.0,
        ), domains)
    }

    /** fraud_logic.rule_boost: realistic combinations, capped at 0.30. */
    fun boost(f: Features): Double {
        var b = 0.0
        if (f.on("has_link") && f.on("secret_count")) b += 0.15
        if (f.on("urgent_count") && f.on("money_count")) b += 0.12
        if (f.on("loan_count") && f.on("urgent_count")) b += 0.12
        if (f.on("vote_link_count") && f.on("has_link")) b += 0.10
        if (f.on("secret_count") && f.on("money_count")) b += 0.15
        if (f.on("threat_count") && f.on("has_link")) b += 0.10
        if (f.on("reward_count") && f.on("money_count")) b += 0.12
        if (f.on("verification_count") && (f.on("money_count") || f.on("has_link"))) b += 0.15
        if (f.on("pressure_count")) b += 0.10
        if (f.on("suspicious_zone") || f.on("suspicious_domain")) b += 0.10
        if (f.on("brand_flag")) b += 0.15
        if (f.on("homoglyph_domain")) b += 0.15
        if (f.on("has_multiple_warnings")) b += 0.08
        if (f["url_count"] > 1) b += 0.05
        return minOf(b, BOOST_CAP)
    }

    // ---------- one-time-code notifications ----------

    /** A bank-style one-time-code SMS: carries a code, warns not to share
     *  it, does not ask for it, names nobody who may get it, and says
     *  nothing else (fraud_logic.is_code_notification). */
    fun isCodeNotification(text: String): Boolean {
        if (text.isEmpty()) return false
        val t = prepare(text)
        val low = simpleLower(t) // Python's re.IGNORECASE compares simple lower case
        return hasCodeSmsShape(t) && !CODE_REQUEST.containsMatchIn(low) &&
            !CODE_EXCEPTION.containsMatchIn(low) && codeMessageIsPlain(t) && codeAddressesAreOfficial(text, t)
    }

    /** The cleaned text carries a code and says not to share it. */
    private fun hasCodeSmsShape(t: String): Boolean {
        val low = simpleLower(t)
        return CODE_WORD.containsMatchIn(low) && CODE_DIGITS.containsMatchIn(t) && CODE_DO_NOT_SHARE.containsMatchIn(low)
    }

    /** A one-time-code message in which an address outside the official list
     *  was really found (fraud_logic.is_code_with_outside_link). Not the
     *  opposite of [isCodeNotification]: a phone number, a request or a person
     *  does not count, a glued sentence is not an address, and the shop of a
     *  purchase is not a link. */
    fun isCodeWithOutsideLink(text: String): Boolean {
        val normalized = prepare(text)
        if (text.isEmpty() || !hasCodeSmsShape(normalized)) return false
        val original = text.replace(CODE_AUTOFILL, " ")
        val written = original.lowercase()
        var shown = original.replace(CODE_ODD_DOT, ".").replace(CODE_GLUED_SENTENCE, ". ")
        if (!CODE_ODD_DOT.containsMatchIn(text)) shown = withoutShop(shown, normalized.lowercase())
        val cleaned = prepare(shown).lowercase()
        if (codeShowsOutsideAddress(shown.lowercase(), cleaned)) return true
        // an address that only cleaning shows is a disguised one ("kaspi.кz", "kaspi。kz")
        if (CODE_DOMAIN.findAll(cleaned).map { it.groups[2]!!.value }.any { it !in written && CODE_ADDRESS.matches(it) }) return true
        // (Latin-letter Russian is no address: cleaning turned it into Cyrillic)
        return CODE_OTHER_DOMAIN.findAll(shown).map { it.groups[2]!!.value.lowercase() }
            .any { it in cleaned && !isOfficialSmsDomain(it) }
    }

    /** The message without the address of the shop a purchase was made in
     *  ([cleaned] is the cleaned text in lower case). One address at most, and
     *  none that looks bad by itself ("kaspi-bank.xyz"). */
    private fun withoutShop(text: String, cleaned: String): String {
        if (!CODE_PURCHASE.containsMatchIn(cleaned) || CODE_NOT_PURCHASE.containsMatchIn(cleaned)) return text
        for (pattern in listOf(CODE_SHOP_AFTER_SUM, CODE_SHOP_BEFORE_SUM)) {
            for (m in pattern.findAll(text)) {
                val group = m.groups[1]!!
                val shop = group.value.lowercase()
                if (isOfficialSmsDomain(shop)) continue
                return if (hasDomainFlag(shop) || CODE_BANK_NAME.containsMatchIn(shop)) text
                else text.substring(0, group.range.first) + " " + text.substring(group.range.last + 1)
            }
        }
        return text
    }

    /** fraud_logic.domain_flags() finds something in this Latin-letter domain. */
    private fun hasDomainFlag(d: String): Boolean =
        brandImpersonation(d) != null || suspiciousDomainWords.any { it in d } || d.length > 20 ||
            suspiciousZones.any { d.endsWith(it) } || countDigits(d) > 0

    private fun codeMessageIsPlain(text: String): Boolean {
        val t = text.lowercase().replace('ё', 'е')
        if (codePointCount(t) > CODE_MAX_LENGTH) return false
        for (clause in t.split(CODE_CLAUSE_SPLIT)) {
            if (CODE_PERSON.containsMatchIn(clause) && !CODE_CLAUSE_DENIES.containsMatchIn(clause)) return false
        }
        for (m in CODE_RU_IMPERATIVE.findAll(t)) {
            val word = m.groups[2]!!
            if (word.value !in CODE_OK_IMPERATIVES && !CODE_NEGATED_BEFORE.containsMatchIn(t.substring(0, word.range.first))) return false
        }
        for (m in CODE_EN_REQUEST.findAll(t)) {
            if (!CODE_EN_NEGATED_BEFORE.containsMatchIn(t.substring(0, m.groups[2]!!.range.first))) return false
        }
        if (CODE_OTHER_REQUEST.containsMatchIn(t) || CODE_PHONE.containsMatchIn(t)) return false
        return CODE_DOMAIN.findAll(t).all { isOfficialSmsDomain(it.groups[2]!!.value) }
    }

    private fun isOfficialSmsDomain(d: String): Boolean = officialSmsDomains.any { d == it || d.endsWith(".$it") }

    /** [text] is the ORIGINAL message: every link and address in it leads to
     *  an official site, and every address the cleaned text shows was really
     *  written that way (fraud_logic._code_addresses_are_official): "hоme.kz"
     *  with a Cyrillic "о" and "h0me.kz" are "home.kz" only after cleaning.
     *  Behind a Cyrillic word, a Latin name with a Latin ending is an address
     *  whatever the ending is ("вход.evil.biz"). A single Latin word there may
     *  be a new sentence ("5 мин.Kaspi"), so "вход.biz" takes a list of endings. */
    private fun codeAddressesAreOfficial(text: String, cleaned: String): Boolean {
        val t = text.lowercase()
        val c = cleaned.lowercase()
        if (CODE_ODD_DOT.containsMatchIn(t) || codeShowsOutsideAddress(t, c)) return false
        val written = CODE_DOTTED_WORD.findAll(t).map { it.value.replace(CODE_NEXT_SENTENCE, "").trimEnd('-') }.toSet()
        return CODE_DOMAIN.findAll(c).all { it.groups[2]!!.value in written }
    }

    /** A link, an IP address or a name with a known ending ([t] is the message
     *  as written, [cleaned] the cleaned text, both in lower case) that does
     *  not lead to an official site. */
    private fun codeShowsOutsideAddress(t: String, cleaned: String): Boolean {
        for (shown in listOf(t, cleaned)) {
            if (CODE_IP.containsMatchIn(shown)) return true
            if (!CODE_HIDDEN_DOMAIN.findAll(shown).all { isOfficialSmsDomain(it.groups[2]!!.value) }) return true
        }
        for (url in extractUrls(t)) {
            val host = CODE_URL_HOST.matchEntire(url.trimEnd { it in ".,;:!?)\"'\u00bb\u201d" }) ?: return true
            if (!isOfficialSmsDomain(host.groupValues[1])) return true
        }
        return !CODE_ADDRESS.findAll(t).all { isOfficialSmsDomain(it.value) }
    }

    // ---------- warning language ----------

    /** Names fraud AND advises not to do something ("МВД предупреждает:
     *  никому не сообщайте код"). Real warnings and scams dressed up as one
     *  both match, so this only adds a note and never changes the score. */
    fun hasWarningLanguage(text: String): Boolean {
        if (text.isEmpty()) return false
        val t = prepare(text).lowercase().replace('ё', 'е')
        return WARN_MARKER.containsMatchIn(t) && WARN_ADVICE.containsMatchIn(t)
    }

    companion object {
        const val BOOST_CAP = 0.30
        /** fraud_logic.CODE_NOTIFICATION_CAP: a real code SMS never reaches the 0.5 line. */
        const val CODE_NOTIFICATION_CAP = 0.35
        /** fraud_logic.CODE_OUTSIDE_LINK_FLOOR: a code SMS with an outside address gets at least this. */
        const val CODE_OUTSIDE_LINK_FLOOR = 0.4
        private const val CODE_MAX_LENGTH = 200

        // Python's \s, \w and \d for text, spelled out (see the class comment)
        private const val S = "\\t\\n\\x0B\\f\\r\\x1C-\\x1F \\x85\\xA0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000"
        private const val W = "\\p{L}\\p{N}_"
        private const val D = "\\p{Nd}"
        private const val B0 = "(?<![$W])" // \b in front of a letter or digit
        private const val B1 = "(?![$W])" // \b after a letter or digit

        private val URL = Regex("https?://[^$S]+|www\\.[^$S]+")
        private val BARE_DOMAIN = Regex(
            "$B0[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\\.[a-z0-9-]+)*\\." +
                "(?:ru|kz|com|net|org|info|xyz|top|site|online|live|icu|click|by|ua|io|me|co)$B1",
            RegexOption.IGNORE_CASE,
        )
        private val NOT_ASCII_WORD = Regex("[^a-z0-9]+")

        private val CODE_WORD = Regex("код|парол|құпия[$S]+сөз|${B0}otp$B1|one[- ]time|verification[$S]+code|${B0}pin$B1")
        private val CODE_DIGITS = Regex("$B0[$D]{4,8}$B1")
        private val CODE_DO_NOT_SHARE = Regex(
            "не[$S]+(сообщайте|передавайте|диктуйте|называйте|отправляйте|присылайте)" +
                "|никому[$S]+не" +
                "|$B0(do not|don'?t|never)[$S]+(share|give|tell|send|forward|reveal|disclose)$B1" +
                "|(бермеңіз|жібермеңіз|айтпаңыз|бөліспеңіз|хабарламаңыз)"
        )
        private val CODE_REQUEST = Regex(
            "(сообщите|передайте|продиктуйте|назовите|отправьте|пришлите|введите|скажите)" +
                "[$S]+(мне[$S]+|нам[$S]+)?(его[$S]+|этот[$S]+|свой[$S]+|ваш[$S]+)?(код|парол|смс|цифр|пин)" +
                "|$B0(send|give|tell|share|provide|read|forward)[$S]+(me[$S]+|us[$S]+)?" +
                "(the[$S]+|your[$S]+|this[$S]+)?(code|password|otp|pin)$B1" +
                "|(айтыңыз|жіберіңіз|беріңіз)[$S]+[^\\n]{0,25}(код|құпия|пин)" +
                "|(код|құпия|пин)[^\\n]{0,80}(айтыңыз|жіберіңіз|беріңіз)"
        )
        private val CODE_EXCEPTION = Regex("${B0}кроме$B1|${B0}except$B1|${B0}басқа$B1|за[$S]+исключением")
        private val CODE_PERSON = Regex(
            "сотрудник|оператор|специалист|консультант|менеджер|безопасност|следовател|звон|свяж" +
                "|(^|[^а-яе])(чат|бот)([^а-яе]|$)|whatsapp|telegram|вотсап|ватсап|телеграм|@" +
                "|қызметкер|маман|қоңырау|хабарлас|байланыс" +
                "|agent|operator|officer|employee|staff|support|call"
        )
        private val CODE_CLAUSE_DENIES = Regex(
            "(^|[^а-яе])(не|ни|даже|никогда|никому)([^а-яе]|$)|тіпті|ешқашан|ешкім|сұрамай" +
                "|(^|[^a-z])(not|never|even|no one|nobody)([^a-z]|$)|n't"
        )
        private val CODE_CLAUSE_SPLIT = Regex("[.!?;:,\\n—–]+|[$S]-[$S]")
        private val CODE_RU_IMPERATIVE = Regex("(^|[^а-яе])([а-яе]{3,}(ите|йте|ьте))(?=[^а-яе]|$)")
        private val CODE_OK_IMPERATIVES = setOf("проигнорируйте", "игнорируйте", "сохраните", "сайте")
        private val CODE_NEGATED_BEFORE = Regex("не[$S]+$")
        private val CODE_OTHER_REQUEST = Regex(
            "(^|[^а-яе])(скажи|назови|продиктуй|отправь|перешли|скинь|ответь)([^а-яе]|$)" +
                "|айтыңыз|жіберіңіз|беріңіз|айтасыз|жібересіз|бересіз|жазыңыз|хабарласыңыз|енгізіңіз"
        )
        private val CODE_EN_REQUEST = Regex(
            "(^|[^a-z])(reply|send it|tell it|give it|read it|forward it|share it|call us|call back)(?=[^a-z]|$)"
        )
        private val CODE_EN_NEGATED_BEFORE = Regex("(not|n't|never)[$S]+$")
        private val CODE_PHONE = Regex(
            "\\+[$D][$D$S\\-()]{9,}|(^|[^$D])8[$S\\-()]*[$D]{3}[$S\\-()]*[$D]{3}[$S\\-()]*[$D]{2}[$S\\-()]*[$D]{2}"
        )
        private val CODE_DOMAIN = Regex("(^|[^a-z0-9@.\\-])((?:[a-z0-9\\-]+\\.)+[a-z]{2,})(?!-*[a-z0-9])")
        private val CODE_URL_HOST = Regex("(?:https?://)?([a-z0-9.\\-]+)(?::[0-9]+)?(?:[/?#].*)?")
        private val CODE_ADDRESS = Regex(
            "[$W\\-]+(?:\\.[$W\\-]+)*\\." +
                "(?:ru|kz|com|net|org|info|xyz|top|site|online|live|icu|click|by|ua|io|me|co" +
                "|shop|store|app|pro|cc|vip|link|club|space|website|su|xn--[a-z0-9\\-]+" +
                "|biz|dev|mobi|tech|fun|lol|buzz|cyou|sbs|cfd|bond|monster|ai|gg|pw|ws|tk|ml|ga|cf|gq|eu|cn|uz|kg|tj" +
                "|рф|рус|қаз|бел|укр|срб|мкд|бг|ею|мон|дети|сайт|онлайн|орг|ком|москва|католик)$B1"
        )
        private val CODE_HIDDEN_DOMAIN = Regex("(^|[^a-z0-9@\\-])\\.((?:[a-z0-9\\-]+\\.)+[a-z]{2,})(?!-*[a-z0-9])")
        private val CODE_IP = Regex( // four numbers up to 255: not a date, an amount or "v1.2.3.4" ("в1.2.3.4" once cleaned)
            "(^|[^a-zв0-9.]|[^0-9]\\.)(?:(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\\.){3}(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])(?![a-z0-9]|\\.[0-9])"
        )
        private val CODE_DOTTED_WORD = Regex("[$W\\-]+(?:\\.[$W\\-]+)+")
        private val CODE_NEXT_SENTENCE = Regex("\\.[а-яёәғқңөұүһі]+$") // no space after the full stop
        private val CODE_ODD_DOT = Regex("[\u3002\uff0e\uff61]") // browsers read these as "."
        // The line phones read to fill in the code: "@kolesa.kz #4821". Not a link.
        private val CODE_AUTOFILL = Regex("(^|[ \\r\\n\\t])@[A-Za-z0-9.\\-]+ #[0-9]{4,8}(?![A-Za-z0-9])")
        // A new sentence without a space before it: a capital, then lower case
        // ("мин.Kaspi Bank", "kaspi.kz.Nikomu"). The endings named here start none.
        private val CODE_GLUED_SENTENCE = Regex(
            "\\.(?!(?:Ru|Kz|Com|Org|Xyz|Biz|Icu|Рф)(?![a-zа-яёәғқңөұүһі]))" +
                "(?=[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ][a-zа-яёәғқңөұүһі]+(?![A-Za-z0-9А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі_\\-/:]|\\.[A-Za-z0-9А-Яа-я]))"
        )
        // An address whose ending is not on the list ("evil.academy"). It must not
        // read as two sentences: a name of three characters or more with a letter in
        // it, a lower-case ending, and no Latin word after it ("Gold.KOD", "1234.kaspi",
        // "with anyone.valid for 5 min").
        private val CODE_OTHER_DOMAIN = Regex(
            "(^|[^A-Za-z0-9@.\\-])((?:[A-Za-z0-9\\-]+\\.)*(?=[0-9\\-]*[A-Za-z])[A-Za-z0-9\\-]{3,}\\.[a-z]{2,})" +
                "(?!-*[A-Za-z0-9]| +[A-Za-z0-9])"
        )
        // A bank names the shop next to the sum ("Оплата 5400 KZT WILDBERRIES.RU",
        // "chocofood.kz 4500 тг"): that address is no reason to worry. Only a bare
        // one in a message about a purchase, which is not about getting the money
        // (back) and sends the reader nowhere.
        private val CODE_PURCHASE = Regex(
            "оплат|покупк|плат[её]ж|сумм|списан|операци|төле|сома|сатып ал" +
                "|oplat|pokupk|platezh|summ|spisan|operaci|tole|satyp al|payment|purchase|transaction"
        )
        private val CODE_NOT_PURCHASE = Regex(
            "отмен|возврат|верн[уиеё]|получ(?!ател)|выплат|зачисл|начисл|компенсац|пособи|выигр" +
                "|болдырма|қайтар|жәрдемақы|[^п] ал(?:у|ыңыз)|перейдите|зайдите|войдите|откройте|ссылк[еу]|өтіңіз|ашыңыз|кіріңіз" +
                "|otmen|vozvrat|vern[ui]|poluch(?!atel)|vyplat|boldyrma|qaitar|cancel|refund|receive|click|visit"
        )
        private const val SP = "[ \\t\\r\\n\u00a0\u202f]"
        private const val CUR = "(?:KZT|kzt|Kzt|ТЕНГЕ|тенге|теңге|ТГ|тг|Тг|TG|tg|tenge|₸|USD|EUR|RUB|РУБ|руб|[$]|€|₽)"
        private const val SHOP = "(?![Ww]{3}\\.)((?:[A-Za-z0-9\\-]+\\.)+[A-Za-z]{2,})"
        private val CODE_SHOP_AFTER_SUM = Regex(
            "(?:[0-9]$SP?$CUR|$CUR$SP?[0-9][0-9 .,\u00a0\u202f]{0,15})(?:[.,]$SP*|$SP+)" +
                "(?:(?:[вВvV]|at|to)$SP+(?:магазине$SP+)?)?$SHOP(?![.,:;!?)]*[^ \\t\\r\\n\u00a0\u202f.,:;!?)])"
        )
        private val CODE_SHOP_BEFORE_SUM = Regex( // not "Не вы? evil.biz 5000 тг"
            "(?:^|[^? \\t\\r\\n\u00a0\u202f]$SP+)$SHOP(?=[.,:]?$SP+(?:(?:на|na)$SP+)?(?:(?:[Сс]умм[ау]|СУММА|[Ss]umm[au]|SUMMA):?$SP+)?" +
                "(?:[0-9][0-9 .,\u00a0\u202f]{0,15}$CUR(?![A-Za-zА-Яа-яЁё])|$CUR$SP?[0-9]))"
        )
        // brandImpersonation() does not know "halyk-pay.com". halykmarket.kz is a real shop.
        private val CODE_BANK_NAME = Regex("bank|jusan|homecredit|halyk(?!market\\.kz$)")

        private val WARN_MARKER = Regex(
            "мошенни|алаяқ|аферист|предупрежда|напомина|ескерт|бдительн|сақ[$S]+болыңыз|осторожн|scam|fraudster|warn"
        )
        private val WARN_ADVICE = Regex(
            "никогда[$S]+не|никому[$S]+не|не[$S]+(звонит|звоним|звонят|просит|просим|просят|запрашива|требу)" +
                "|не[$S]+(сообщайте|передавайте|называйте|диктуйте|переводите|переходите|открывайте" +
                "|устанавливайте|отправляйте|перечисляйте|оформляйте|давайте|верьте|оплачивайте" +
                "|вводите|скачивайте|делитесь|сканируйте|отвечайте)" +
                "|ешқашан|айтпаңыз|бермеңіз|аудармаңыз|ашпаңыз|өтпеңіз|орнатпаңыз|жібермеңіз|бөліспеңіз|сенбеңіз" +
                "|(never|do not|don'?t)[$S]+(share|give|tell|send|click|transfer|open|install|ask|pay)"
        )

        fun parse(rulesJson: String, translit: Translit?): FraudRules =
            FraudRules(JsonReader.obj(JsonReader.parse(rulesJson)), translit)

        fun load(input: InputStream, translit: Translit?): FraudRules =
            FraudRules(JsonReader.obj(JsonReader.parse(input)), translit)

        /** Only [commonWords], for the light model, which needs no other rule. */
        fun loadCommonWords(input: InputStream): Set<String> = commonWordsIn(JsonReader.obj(JsonReader.parse(input)))

        private fun commonWordsIn(r: Map<String, Any?>): Set<String> = JsonReader.strings(r["common_words"]).toSet()

        private fun lowered(v: Any?): List<String> = JsonReader.strings(v).map { it.lowercase() }

        // ---------- Python string helpers ----------

        internal inline fun eachCodePoint(s: String, block: (Int) -> Unit) {
            var i = 0
            while (i < s.length) {
                val cp = s.codePointAt(i)
                block(cp)
                i += Character.charCount(cp)
            }
        }

        internal fun codePointCount(s: String): Int = s.codePointCount(0, s.length)

        /** Python str.lower() without its multi-character cases, as re.IGNORECASE folds. */
        private fun simpleLower(s: String): String {
            val sb = StringBuilder(s.length)
            eachCodePoint(s) { sb.appendCodePoint(Character.toLowerCase(it)) }
            return sb.toString()
        }

        /** Python's \w: a letter, a number of any kind, or "_". */
        internal fun isWordChar(cp: Int): Boolean = cp == '_'.code || Character.isLetter(cp) || isNumber(cp)

        private fun isNumber(cp: Int): Boolean = when (Character.getType(cp).toByte()) {
            Character.DECIMAL_DIGIT_NUMBER, Character.LETTER_NUMBER, Character.OTHER_NUMBER -> true
            else -> false
        }

        /** True if [word] occurs in [text] at the start of a word (Python's
         *  r"\b" + re.escape(word); the lists' words all start with a letter). */
        internal fun hasWordStart(text: String, word: String): Boolean {
            var at = text.indexOf(word)
            while (at >= 0) {
                if (at == 0 || !isWordChar(text.codePointBefore(at))) return true
                at = text.indexOf(word, at + 1)
            }
            return false
        }

        /** Python's str.split() without arguments. */
        internal fun pySplit(s: String): List<String> {
            val out = ArrayList<String>()
            val cur = StringBuilder()
            eachCodePoint(s) { cp ->
                if (FraudScorer.isPyWhitespace(cp)) {
                    if (cur.isNotEmpty()) { out.add(cur.toString()); cur.setLength(0) }
                } else {
                    cur.appendCodePoint(cp)
                }
            }
            if (cur.isNotEmpty()) out.add(cur.toString())
            return out
        }

        // Python's str.isdigit(): decimal digits plus the "digit" characters
        // such as superscripts and circled numbers (Numeric_Type=Digit).
        private val DIGIT_RANGES = intArrayOf(
            0xB2, 0xB3, 0xB9, 0xB9, 0x1369, 0x1371, 0x19DA, 0x19DA, 0x2070, 0x2070, 0x2074, 0x2079, 0x2080, 0x2089,
            0x2460, 0x2468, 0x2474, 0x247C, 0x2488, 0x2490, 0x24EA, 0x24EA, 0x24F5, 0x24FD, 0x24FF, 0x24FF,
            0x2776, 0x277E, 0x2780, 0x2788, 0x278A, 0x2792, 0x10A40, 0x10A43, 0x10E60, 0x10E68, 0x11052, 0x1105A,
            0x1F100, 0x1F10A,
        )

        internal fun isPyDigit(cp: Int): Boolean {
            if (cp in 0x30..0x39) return true
            if (cp < 0xB2) return false
            if (Character.getType(cp).toByte() == Character.DECIMAL_DIGIT_NUMBER) return true
            for (k in DIGIT_RANGES.indices step 2) if (cp in DIGIT_RANGES[k]..DIGIT_RANGES[k + 1]) return true
            return false
        }

        internal fun countDigits(s: String): Int {
            var n = 0
            eachCodePoint(s) { if (isPyDigit(it)) n++ }
            return n
        }

        /** Python's round(x, 2): the exact binary value, half to even. */
        internal fun pyRound2(x: Double): Double =
            BigDecimal(x).setScale(2, RoundingMode.HALF_EVEN).toPlainString().toDouble()

        internal fun levenshtein(a: String, b: String): Int {
            if (a == b) return 0
            if (a.isEmpty()) return b.length
            if (b.isEmpty()) return a.length
            var prev = IntArray(b.length + 1) { it }
            for (i in 1..a.length) {
                val cur = IntArray(b.length + 1)
                cur[0] = i
                for (j in 1..b.length) {
                    val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                    cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
                }
                prev = cur
            }
            return prev[b.length]
        }
    }
}
