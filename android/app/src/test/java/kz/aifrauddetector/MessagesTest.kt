package kz.aifrauddetector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MessagesTest {

    @Test
    fun knownMessengersAreGrouped() {
        assertEquals("whatsapp", Messages.groupOf("com.whatsapp"))
        assertEquals("telegram", Messages.groupOf("org.telegram.messenger"))
        assertEquals("sms", Messages.groupOf("com.google.android.apps.messaging"))
        assertNull(Messages.groupOf("com.android.chrome"))
    }

    @Test
    fun summariesAndShortTextsAreSkipped() {
        assertFalse(Messages.isWorthChecking("ok"))
        assertFalse(Messages.isWorthChecking("3 new messages"))
        assertFalse(Messages.isWorthChecking("2 новых сообщения"))
        assertTrue(Messages.isWorthChecking("Ваша карта заблокирована"))
    }

    @Test
    fun conversationRepostedInEveryNotificationIsCheckedOnce() {
        val cache = Messages.SeenCache()
        val first = Messages.newTexts("com.whatsapp", listOf(Messages.Message("Привет, как дела у тебя?")), cache)
        val second = Messages.newTexts("com.whatsapp",
            listOf(Messages.Message("Привет, как дела у тебя?"), Messages.Message("Назови код из SMS срочно")), cache)
        assertEquals(listOf("Привет, как дела у тебя?"), first)
        assertEquals(listOf("Назови код из SMS срочно"), second)
    }

    @Test
    fun theSameTextIsNewAgainOnlyInALaterMessage() {
        val text = "Назови код из SMS срочно"
        val cache = Messages.SeenCache()
        // one notification with this text sent at these times: is it to be checked, once?
        fun isNew(app: String, vararg times: Long): Boolean {
            val found = Messages.newTexts(app, times.map { Messages.Message(text, it) }, cache)
            assertTrue("$found", found.isEmpty() || found == listOf(text))
            return found.isNotEmpty()
        }
        val t = 1_798_000_000_000L
        assertTrue(isNew("com.whatsapp", t))
        assertFalse("the conversation posted again", isNew("com.whatsapp", t))
        assertFalse("not more than 5 s later", isNew("com.whatsapp", t + 5_000))
        assertTrue("sent again", isNew("com.whatsapp", t + 10_001))
        assertFalse("an older copy", isNew("com.whatsapp", t))
        assertFalse("both posted again", isNew("com.whatsapp", t, t + 10_001))
        assertTrue("two more at once", isNew("com.whatsapp", t, t + 60_000, t + 120_000))
        assertFalse(isNew("com.whatsapp", t + 60_000))
        assertFalse("no time: as before", isNew("com.whatsapp", 0))
        assertTrue("another app", isNew("org.telegram.messenger", t))
    }

    @Test
    fun withoutAMessageTimeARepeatedTextStaysSilent() {
        val cache = Messages.SeenCache()
        assertTrue(cache.firstTime("p", "a"))
        assertFalse(cache.firstTime("p", "a"))
        assertFalse("can be the same message, now with its time", cache.firstTime("p", "a", 1_000_000))
        assertTrue(cache.firstTime("p", "a", 1_005_001))
    }

    @Test
    fun cacheForgetsOldestBeyondCapacity() {
        val cache = Messages.SeenCache(capacity = 2)
        assertTrue(cache.firstTime("p", "a"))
        assertTrue(cache.firstTime("p", "b"))
        assertTrue(cache.firstTime("p", "c"))
        assertTrue(cache.firstTime("p", "a")) // evicted, so seen as new again
    }
}
