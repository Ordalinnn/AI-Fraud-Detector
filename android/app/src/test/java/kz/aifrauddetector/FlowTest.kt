package kz.aifrauddetector

import android.app.Notification
import android.app.NotificationManager
import android.app.Person
import android.content.Context
import android.os.Process
import android.service.notification.StatusBarNotification
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.util.ReflectionHelpers

/**
 * End-to-end on a simulated Android (Robolectric): a WhatsApp-style
 * notification arrives -> the listener extracts the text -> scores it on
 * the device -> posts (or doesn't post) a warning.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class FlowTest {

    private lateinit var ctx: Context
    private lateinit var watcher: NotificationWatcher
    private lateinit var nm: NotificationManager

    @Before
    fun setUp() {
        ctx = RuntimeEnvironment.getApplication()
        watcher = Robolectric.buildService(NotificationWatcher::class.java).create().get()
        nm = ctx.getSystemService(NotificationManager::class.java)
        Store(ctx).clearAlerts()
        Store(ctx).clearMistakes()
        Store(ctx).sensitivity = Sensitivity.NORMAL
        Scorer.get(ctx) // loaded here, not by a background warm-up in the middle of a test
    }

    private fun messaging(vararg texts: String): Notification =
        conversation(*texts.mapIndexed { i, t -> t to i.toLong() }.toTypedArray())

    /** Messages and the time each was sent. */
    private fun conversation(vararg messages: Pair<String, Long>): Notification {
        val me = Person.Builder().setName("Me").build()
        val them = Person.Builder().setName("+7 700 000 00 00").build()
        val style = Notification.MessagingStyle(me)
        for ((text, time) in messages) style.addMessage(Notification.MessagingStyle.Message(text, time, them))
        return Notification.Builder(ctx, "x").setSmallIcon(R.drawable.ic_stat_shield).setStyle(style).build()
    }

    private fun plain(text: String): Notification =
        Notification.Builder(ctx, "x").setSmallIcon(R.drawable.ic_stat_shield)
            .setContentTitle("Kaspi").setContentText(text).build()

    @Suppress("DEPRECATION")
    private fun post(pkg: String, n: Notification) = watcher.onNotificationPosted(
        StatusBarNotification(pkg, pkg, 1, null, 10123, 0, 0, n, Process.myUserHandle(), System.currentTimeMillis()))

    private fun warnings() = shadowOf(nm).allNotifications.filter {
        it.extras.getCharSequence(Notification.EXTRA_TITLE)?.startsWith("⚠️") == true
    }

    @Test
    fun scamInWhatsAppProducesOneWarning() {
        val scam = "Здравствуйте, это служба безопасности банка. Ваша карта заблокирована, назовите код из SMS"
        post("com.whatsapp", messaging("Привет, как дела?", scam))
        assertEquals(1, warnings().size)
        val a = Store(ctx).alerts().single()
        assertEquals("WhatsApp", a.app)
        assertEquals(scam, a.text)
        assertTrue(a.probability >= 0.5)

        // WhatsApp re-posts the whole conversation with the next message:
        nm.cancelAll()
        post("com.whatsapp", messaging("Привет, как дела?", scam, "Ок, жду"))
        assertEquals("same scam must not be warned about twice", 0, warnings().size)
    }

    @Test
    fun theSameScamSentAgainWarnsAgain() {
        val sms = "com.google.android.apps.messaging"
        val scam = "Ваша карта заблокирована, срочно назовите код из SMS сотруднику банка"
        val other = "Служба безопасности банка: на вас оформляют кредит, срочно назовите код из SMS"
        val t = 1_798_000_000_000L
        post(sms, conversation(scam to t))
        post(sms, conversation(other to t + 20_000))
        assertEquals(2, warnings().size)

        nm.cancelAll() // the user swiped them away
        post(sms, conversation(scam to t, "Ок, жду" to t + 30_000))
        assertEquals("the same message posted again", 0, warnings().size)
        post(sms, conversation(scam to t, "Ок, жду" to t + 30_000, scam to t + 60_000))
        assertEquals("the same text sent a minute later", 1, warnings().size)
        assertEquals("one entry for each text, the newest first", listOf(scam, other), Store(ctx).alerts().map { it.text })

        nm.cancelAll()
        Store(ctx).addMistake(Mistakes.makeEntry(scam, predictedFraud = true, probability = 0.97, source = "test"))
        post(sms, conversation(scam to t + 120_000))
        assertEquals("marked \"not fraud\"", 0, warnings().size)
    }

    /** Google Messages on Android 14, as android/ci/warning_stress.sh saw it:
     *  an SMS from anyone brings every chat again and a summary of all chats. */
    @Test
    fun chatsThatComeAgainWithEveryNewSmsStaySilent() {
        val sms = "com.google.android.apps.messaging"
        val scam = "Ваша карта заблокирована, срочно назовите код из SMS сотруднику банка"
        val ordinary = "Привет! Урок математики перенесли на пятницу, не забудь тетрадь"
        val t = 1_798_488_516_487L
        val summary = Notification.Builder(ctx, "x").setSmallIcon(R.drawable.ic_stat_shield)
            .setStyle(Notification.InboxStyle().addLine("+7 700 000 00 00: $scam"))
            .setGroup("chats").setGroupSummary(true).build()
        post(sms, conversation(scam to t))
        assertEquals(1, warnings().size)

        nm.cancelAll()
        post(sms, conversation(scam to t))
        post(sms, summary)
        assertEquals("somebody else's SMS came", 0, warnings().size)
        // Android can drop the notification with the repeat, then the next one has it
        val chat = conversation(scam to t, scam to t + 69_834, ordinary to t + 101_294)
        post(sms, chat)
        assertEquals("the same text sent again", 1, warnings().size)

        nm.cancelAll()
        post(sms, chat)
        post(sms, summary)
        assertEquals("nothing new", 0, warnings().size)
    }

    /** The model gives this message 0.99998; without the list of common words
     *  "здравствуйте" is third among its suspicious words. */
    @Test
    fun nothingShows100PercentOrAGreetingAsSuspicious() {
        post("com.whatsapp", messaging("Здравствуйте, это служба безопасности банка. Ваша карта заблокирована, назовите код из SMS"))
        val a = Store(ctx).alerts().single()
        assertTrue("p=${a.probability}", a.probability > 0.995) // the score itself stays as it is
        assertTrue("${a.words}", a.words.size == 3 && "здравствуйте" !in a.words)
        assertEquals(ctx.getString(R.string.alert_title, 99),
            warnings().single().extras.getCharSequence(Notification.EXTRA_TITLE).toString())
        val root = Robolectric.buildActivity(MainActivity::class.java).setup().get().window.decorView
        val recent = views(root).filterIsInstance<android.widget.TextView>().map { it.text.toString() }
            .single { it.contains("· WhatsApp ·") }
        assertTrue(recent, recent.contains(" 99% "))
    }

    /** Phones stop apps in the background; the message then waits in the shade. */
    @Test
    fun messagesThatCameWhileTheAppWasStoppedAreCheckedOnce() {
        val scam = "Служба безопасности банка: на вас оформляют кредит, срочно назовите код из SMS"
        val sms = "com.google.android.apps.messaging"
        post(sms, plain("Ваша карта заблокирована, срочно назовите код из SMS сотруднику банка"))
        assertEquals(1, Store(ctx).alerts().size)

        // how many warnings the app posts once it is back
        fun restartedWith(vararg shade: Pair<Notification, Long>): Int {
            nm.cancelAll()
            watcher = Robolectric.buildService(NotificationWatcher::class.java).create().get()
            for ((n, time) in shade) shadowOf(watcher).addActiveNotification(StatusBarNotification(
                sms, sms, n.hashCode(), null, 10123, 0, 0, n, Process.myUserHandle(), time))
            watcher.onListenerConnected()
            return warnings().size
        }
        val now = System.currentTimeMillis()
        val old = plain("Ваша карта заблокирована, срочно назовите код из SMS сотруднику банка") to now - 60_000
        assertEquals("checked before the stop: no second warning", 0, restartedWith(old))
        val new = plain(scam) to now + 60_000
        assertEquals("came while the app was stopped", 1, restartedWith(old, new))
        assertEquals(scam, Store(ctx).alerts().first().text)
        assertEquals("nothing new since", 0, restartedWith(old, new))
    }

    @Test
    fun messageMarkedNotFraudIsNotWarnedAboutAgain() {
        val text = "Ваша карта заблокирована, срочно назовите код из SMS сотруднику банка"
        val store = Store(ctx)
        store.addMistake(Mistakes.makeEntry(text, predictedFraud = true, probability = 0.97, source = "test"))
        post("com.google.android.apps.messaging", plain(text))
        assertEquals(0, warnings().size)
        // a different scam is still caught
        post("com.google.android.apps.messaging", plain("Срочно! Ваша карта заблокирована. Подтвердите данные по ссылке http://kaspi-login.xyz и введите код"))
        assertEquals(1, warnings().size)
        // clearing the marks brings warnings back
        store.clearMistakes()
        post("com.whatsapp", messaging(text))
        assertEquals(2, warnings().size)
    }

    @Test
    fun theAppRunsTheFullModel() {
        assertTrue("fell back to the light model", Scorer.get(ctx) is EnsembleScorer)
    }

    @Test
    fun aDamagedModelFileLeavesTheLightModelWorking() {
        val scorer = Scorer.load { name ->
            if (name == "ensemble_model.bin") ctx.assets.open(name).readBytes().copyOf(1_000_000).inputStream() else ctx.assets.open(name)
        }
        assertTrue(scorer is FraudScorer)
        assertTrue(scorer.analyze("Ваша карта заблокирована, срочно назовите код из SMS").probability > 0.5)
        assertTrue(scorer.analyze("Привет, как дела?").probability < 0.5)
        assertEquals(listOf("сообщите", "код"), scorer.analyze("Здравствуйте, сообщите код").suspiciousWords)
    }

    @Test
    fun scamInLatinLettersProducesAWarning() {
        // the light model gives this one 0.11
        post("com.whatsapp", messaging("Privet! Urok matematiki perenesli na pyatnitsu, ne zabud tetrad"))
        assertEquals(0, warnings().size)
        post("com.whatsapp", messaging("Vasha karta zablokirovana, srochno soobshchite kod iz SMS"))
        assertEquals(1, warnings().size)
    }

    @Test
    fun genuineCodeSmsIsNotWarnedAboutAtAnySetting() {
        // without the code-SMS rule the model gives it 0.92
        val sms = "Код 5531 для подтверждения платежа. Никому не сообщайте код. Код действителен только 5 минут."
        for (s in Sensitivity.entries) {
            Store(ctx).sensitivity = s
            // a fresh watcher: the old one has already seen the message
            watcher = Robolectric.buildService(NotificationWatcher::class.java).create().get()
            post("com.google.android.apps.messaging", plain(sms))
            assertEquals("$s", 0, warnings().size)
        }
    }

    @Test
    fun policeWarningIsShownWithTheNote() {
        post("com.whatsapp", messaging("Полиция предупреждает: мошенники звонят от имени банка и просят назвать код из SMS. Никому не сообщайте коды и не переводите деньги."))
        val note = ctx.getString(R.string.note_warning_language)
        assertTrue(Store(ctx).alerts().single().warningLanguage)
        assertTrue(warnings().single().extras.getCharSequence(Notification.EXTRA_BIG_TEXT)!!.contains(note))
        // an ordinary scam has no such note
        post("com.whatsapp", messaging("Ваша карта заблокирована, срочно назовите код из SMS сотруднику банка"))
        assertEquals(1, warnings().count { it.extras.getCharSequence(Notification.EXTRA_BIG_TEXT)!!.contains(note) })
        assertEquals(2, warnings().size)
    }

    @Test
    fun codeSmsWithAnOutsideAddressIsShownWithItsNote() {
        val sms = "com.google.android.apps.messaging"
        post(sms, plain("Код: 4821. Никому не сообщайте код. kolesa.kz")) // yellow, no warning
        assertEquals(0, warnings().size)
        post(sms, plain("Полиция предупреждает: мошенники просят назвать код. Код: 4821. Никому не сообщайте код. evil.biz"))
        assertTrue(Store(ctx).alerts().single().codeOutsideLink)
        val shown = warnings().single().extras.getCharSequence(Notification.EXTRA_BIG_TEXT)!!
        assertTrue("$shown", shown.contains(ctx.getString(R.string.note_code_outside_link)) &&
            !shown.contains(ctx.getString(R.string.note_warning_language)))
    }

    /** A list saved by an older version has no "outside_link". */
    @Test
    fun alertsOfAnOlderVersionAreStillRead() {
        ctx.getSharedPreferences("settings", Context.MODE_PRIVATE).edit().putString("alerts",
            """[{"id":1,"time":2,"app":"SMS","text":"t","p":0.9,"words":["код"],"warning":true}]""").apply()
        val old = Store.Alert(1, 2, "SMS", "t", 0.9, listOf("код"), warningLanguage = true)
        assertEquals(listOf(old), Store(ctx).alerts())
        Store(ctx).addAlert(old.copy(id = 2, codeOutsideLink = true))
        assertEquals(listOf(true, false), Store(ctx).alerts().map { it.codeOutsideLink })
    }

    @Test
    fun removeAlertKeepsTheOthersInOrder() {
        val store = Store(ctx)
        for (i in 1..3) store.addAlert(Store.Alert(i, i.toLong(), "SMS", "t$i", 0.9, emptyList()))
        store.removeAlert(2)
        assertEquals(listOf(3, 1), store.alerts().map { it.id })
    }

    @Test
    fun ordinaryMessagesProduceNoWarning() {
        post("com.whatsapp", messaging("Привет! Урок математики перенесли на пятницу, не забудь тетрадь"))
        post("org.telegram.messenger", messaging("Мама, я буду дома в восемь, купить хлеба?"))
        assertEquals(0, warnings().size)
    }

    @Test
    fun plainSmsNotificationIsChecked() {
        post("com.google.android.apps.messaging",
            plain("Срочно! Ваша карта заблокирована. Подтвердите данные по ссылке http://kaspi-login.xyz и введите код"))
        assertEquals(1, warnings().size)
    }

    @Test
    fun unwatchedAppsAndDisabledGroupsAreIgnored() {
        val scam = "Ваша карта заблокирована, срочно назовите код из SMS сотруднику банка"
        post("com.android.chrome", plain(scam))
        Store(ctx).setGroupEnabled("telegram", false)
        post("org.telegram.messenger", messaging(scam))
        assertEquals(0, warnings().size)
        Store(ctx).setGroupEnabled("telegram", true)
    }

    @Test
    fun mainScreenOpensAndDemoWarningWorks() {
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup().get()
        val demo = activity.getString(R.string.btn_demo)
        val button = findButton(activity.window.decorView, demo)
        button.performClick()
        assertEquals(1, warnings().size)
    }

    /** Android 13+ refuses notification access to an app installed from a file. */
    private fun screenShowsTheRestrictedHint(accessOn: Boolean): Boolean {
        android.provider.Settings.Secure.putString(ctx.contentResolver, "enabled_notification_listeners",
            if (accessOn) android.content.ComponentName(ctx, NotificationWatcher::class.java).flattenToString() else "")
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup().get()
        val root = activity.window.decorView
        val texts = views(root).filterIsInstance<android.widget.TextView>().map { it.text.toString() }
        assertTrue(texts.contains(ctx.getString(if (accessOn) R.string.status_on else R.string.status_off)))
        val shown = texts.contains(ctx.getString(R.string.restricted_hint))
        assertEquals(shown, texts.contains(ctx.getString(R.string.btn_app_info)))
        if (shown) {
            findButton(root, ctx.getString(R.string.btn_app_info)).performClick()
            val opened = shadowOf(activity).nextStartedActivity
            assertEquals(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS, opened.action)
            assertEquals("package:" + ctx.packageName, opened.dataString)
            assertEquals(ctx.applicationInfo.uid, opened.getIntExtra("uId", -1))
        }
        return shown
    }

    @Test
    fun restrictedHintIsShownUntilAccessIsOn() {
        assertTrue(screenShowsTheRestrictedHint(accessOn = false))
        assertTrue(!screenShowsTheRestrictedHint(accessOn = true))
    }

    private fun onAndroid(sdk: Int, check: () -> Unit) {
        val version = android.os.Build.VERSION::class.java
        val real = android.os.Build.VERSION.SDK_INT
        ReflectionHelpers.setStaticField(version, "SDK_INT", sdk)
        try { check() } finally { ReflectionHelpers.setStaticField(version, "SDK_INT", real) }
    }

    @Test
    fun olderAndroidGetsNoRestrictedHint() = onAndroid(32) {
        assertTrue(!screenShowsTheRestrictedHint(accessOn = false))
    }

    /** Android 15 hides some messages from us: the screen says so. */
    @Test
    fun theScreenSaysThatAndroidHidesMessages() {
        fun saysIt(): Boolean {
            android.provider.Settings.Secure.putString(ctx.contentResolver, "enabled_notification_listeners",
                android.content.ComponentName(ctx, NotificationWatcher::class.java).flattenToString())
            val screen = Robolectric.buildActivity(MainActivity::class.java).setup().get().window.decorView
            return views(screen).filterIsInstance<android.widget.TextView>()
                .any { it.text.toString() == ctx.getString(R.string.hidden_messages) }
        }
        onAndroid(34) { assertTrue(!saysIt()) }
        onAndroid(35) { assertTrue(saysIt()) }
    }

    /** A phone has a list of languages; the first one we have texts in must win. */
    @Test
    fun theAppSpeaksThePhonesFirstLanguage() {
        fun checkButton(languages: String): String {
            val conf = android.content.res.Configuration(ctx.resources.configuration)
            conf.setLocales(android.os.LocaleList.forLanguageTags(languages))
            return ctx.createConfigurationContext(conf).getString(R.string.btn_check)
        }
        for ((languages, want) in listOf(
            "ru-RU" to "Проверить", "ru-RU,en-US" to "Проверить", "ru-KZ,kk-KZ,en-US" to "Проверить",
            "kk-KZ" to "Тексеру", "kk-KZ,ru-KZ" to "Тексеру", "en-US,ru-RU" to "Check",
            "uz-UZ,ru-RU,en-US" to "Проверить", "uz-UZ" to "Проверить", // no Uzbek texts
        )) assertEquals(languages, want, checkButton(languages))
    }

    @Test
    fun manualCheckShowsTheVerdictAndTheNotes() {
        val root = Robolectric.buildActivity(MainActivity::class.java).setup().get().window.decorView
        val verdicts = listOf(R.string.verdict_fraud, R.string.verdict_caution, R.string.verdict_safe).map { ctx.getString(it) }
        val colors = mutableMapOf<String, Int>()
        fun shown(message: String): String {
            views(root).filterIsInstance<android.widget.EditText>().single().setText(message)
            findButton(root, ctx.getString(R.string.btn_check)).performClick()
            val view = views(root).filterIsInstance<android.widget.TextView>()
                .single { v -> verdicts.any { v.text.toString().contains(it) } }
            val text = view.text.toString()
            colors[verdicts.single { text.contains(it) }] = view.currentTextColor // one verdict, not two
            return text
        }
        val scam = shown("Ваша карта заблокирована, назовите код из SMS")
        assertTrue(scam, scam.contains(ctx.getString(R.string.verdict_fraud)) && scam.contains("заблокирована"))
        assertTrue(scam, scam.contains(" 99% ")) // the model gives it 0.9999
        val code = shown("Код 5531 для подтверждения платежа. Никому не сообщайте код. Код действителен только 5 минут.")
        assertTrue(code, code.contains(ctx.getString(R.string.verdict_safe)) &&
            code.contains(ctx.getString(R.string.note_code_notification)))
        val warning = shown("Полиция предупреждает: мошенники просят назвать код из SMS. Никому не сообщайте коды.")
        assertTrue(warning, warning.contains(ctx.getString(R.string.note_warning_language)))
        val outside = shown("Код: 4821. Никому не сообщайте код. вход.evil.biz")
        assertTrue(outside, outside.contains(" 40% ") && outside.contains(ctx.getString(R.string.verdict_caution)) &&
            outside.contains(ctx.getString(R.string.note_code_outside_link)))
        assertEquals("$colors", 3, colors.values.toSet().size) // each verdict has its own color
    }

    private fun views(v: android.view.View): List<android.view.View> =
        listOf(v) + if (v is android.view.ViewGroup) (0 until v.childCount).flatMap { views(v.getChildAt(it)) } else emptyList()

    private fun findButton(v: android.view.View, label: String): android.widget.Button {
        if (v is android.widget.Button && v.text == label) return v
        if (v is android.view.ViewGroup) for (i in 0 until v.childCount) {
            runCatching { return findButton(v.getChildAt(i), label) }
        }
        throw NoSuchElementException(label)
    }
}
