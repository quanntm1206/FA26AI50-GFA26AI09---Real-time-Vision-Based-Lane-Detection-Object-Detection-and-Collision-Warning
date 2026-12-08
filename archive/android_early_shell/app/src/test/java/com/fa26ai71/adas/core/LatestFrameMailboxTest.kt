package com.fa26ai71.adas.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class LatestFrameMailboxTest {
    @Test
    fun `new frame replaces unprocessed old frame`() {
        val mailbox = LatestFrameMailbox<Int>()

        assertNull(mailbox.offer(1))
        assertEquals(1, mailbox.offer(2))
        assertEquals(2, mailbox.pollLatest())
        assertNull(mailbox.pollLatest())
        assertEquals(1L, mailbox.droppedCount)
    }
}
