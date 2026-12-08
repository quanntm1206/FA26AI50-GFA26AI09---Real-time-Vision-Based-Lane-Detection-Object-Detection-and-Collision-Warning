package com.fa26ai71.adas.core

import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

class LatestFrameMailbox<T> {
    private val latest = AtomicReference<T?>(null)
    private val dropped = AtomicLong(0L)

    val droppedCount: Long
        get() = dropped.get()

    fun offer(frame: T): T? {
        val replaced = latest.getAndSet(frame)
        if (replaced != null) {
            dropped.incrementAndGet()
        }
        return replaced
    }

    fun pollLatest(): T? = latest.getAndSet(null)
}
