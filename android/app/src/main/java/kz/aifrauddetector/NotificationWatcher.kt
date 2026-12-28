package kz.aifrauddetector

import android.app.Notification
import android.os.Bundle
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import android.util.Log

/**
 * Reads the text of incoming notifications from the messaging apps the
 * user selected, scores each new message on the phone, and posts a warning
 * when the risk is above the chosen sensitivity. Nothing leaves the device:
 * the app doesn't even have the INTERNET permission.
 */
class NotificationWatcher : NotificationListenerService() {

    private val cache = Messages.SeenCache()

    override fun onListenerConnected() {
        super.onListenerConnected()
        Log.i(TAG, "listener connected")
        Scorer.warmUp(this)
        // Phones stop apps in the background, and Android connects us again
        // later. What came in between is still in the notification shade.
        val checked = Store(this).checkedUntil
        val missed = try {
            activeNotifications?.filter { it.postTime > checked }?.sortedBy { it.postTime }
        } catch (e: Exception) {
            Log.w(TAG, "could not read the notification shade", e)
            null
        }
        missed?.forEach { onNotificationPosted(it) }
    }

    override fun onListenerDisconnected() {
        super.onListenerDisconnected()
        Log.i(TAG, "listener disconnected")
    }

    override fun onNotificationPosted(sbn: StatusBarNotification) {
        try {
            handle(sbn)
        } catch (e: Exception) {
            Log.w(TAG, "could not check notification", e) // never crash the listener
        }
    }

    private fun handle(sbn: StatusBarNotification) {
        if (sbn.packageName == packageName) return
        val group = Messages.groupOf(sbn.packageName) ?: return
        val store = Store(this)
        if (!store.isGroupEnabled(group)) return
        val n = sbn.notification
        // Only when android/ci/warning_stress.sh switches it on: what the
        // notification is made of, in numbers, never the text
        if (Log.isLoggable(TAG, Log.DEBUG)) Log.d(TAG, shape(sbn))
        if (n.flags and Notification.FLAG_GROUP_SUMMARY != 0) return

        val texts = Messages.newTexts(sbn.packageName, candidateTexts(n.extras), cache)
        if (texts.isNotEmpty()) check(texts, sbn.packageName, group, store)
        // Only now: if the phone stops the app before this line, the message
        // gets checked when Android connects us again.
        store.checkedUntil = maxOf(store.checkedUntil, sbn.postTime)
    }

    private fun check(texts: List<String>, app: String, group: String, store: Store) {
        val scorer = Scorer.get(this)
        val sensitivity = store.sensitivity
        for (text in texts) {
            // the user said "not fraud" about this exact message before
            if (store.isMarkedNotFraud(text)) continue
            val r = scorer.analyze(text)
            if (sensitivity.warns(r)) {
                val alert = Store.Alert(
                    id = (app + text).hashCode(),
                    time = System.currentTimeMillis(),
                    app = Alerts.appLabel(this, group),
                    text = text,
                    probability = r.probability,
                    words = r.suspiciousWords,
                    warningLanguage = r.warningLanguage,
                    codeOutsideLink = r.codeOutsideLink,
                )
                store.addAlert(alert)
                Alerts.show(this, alert)
                Log.i(TAG, "warning posted") // never the message itself
            }
        }
    }

    private fun shape(sbn: StatusBarNotification): String {
        val n = sbn.notification
        val e = n.extras
        @Suppress("DEPRECATION")
        val messages = e.getParcelableArray(Notification.EXTRA_MESSAGES)?.map {
            val b = it as? Bundle
            "${b?.getCharSequence("text")?.length} at ${b?.getLong("time")}"
        }
        val lines = e.getCharSequenceArray(Notification.EXTRA_TEXT_LINES)?.map { it?.length }
        return "got ${sbn.key.hashCode()} posted ${sbn.postTime} when ${n.`when`} flags ${n.flags}" +
            " style ${e.getString(Notification.EXTRA_TEMPLATE)?.substringAfterLast('$')} messages $messages" +
            " bigText ${e.getCharSequence(Notification.EXTRA_BIG_TEXT)?.length}" +
            " text ${e.getCharSequence(Notification.EXTRA_TEXT)?.length} lines $lines"
    }

    /** Message texts carried by a notification. MessagingStyle (WhatsApp,
     *  Telegram, Google Messages) lists every message of the conversation;
     *  others put the text in EXTRA_BIG_TEXT / EXTRA_TEXT / EXTRA_TEXT_LINES. */
    private fun candidateTexts(extras: Bundle): List<Messages.Message> {
        val out = ArrayList<Messages.Message>()
        @Suppress("DEPRECATION")
        val messages = extras.getParcelableArray(Notification.EXTRA_MESSAGES)
        if (messages != null) {
            for (m in messages) {
                val b = m as? Bundle ?: continue
                b.getCharSequence("text")?.let { out.add(Messages.Message(it, b.getLong("time"))) }
            }
        }
        if (out.isEmpty()) {
            out.add(Messages.Message(extras.getCharSequence(Notification.EXTRA_BIG_TEXT) ?: extras.getCharSequence(Notification.EXTRA_TEXT)))
            extras.getCharSequenceArray(Notification.EXTRA_TEXT_LINES)?.forEach { out.add(Messages.Message(it)) }
        }
        return out
    }

    companion object { private const val TAG = "FraudWatcher" }
}
